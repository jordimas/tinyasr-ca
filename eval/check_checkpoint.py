"""Decode a few clips directly with the training model, bypassing pack export and VAD."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch
from lhotse import Fbank, FbankConfig, Recording


@torch.no_grad()
def paired_loss(model, sp, params, run, extractor, device, pairs):
    """Compare correct and swapped transcripts for pairs of equal-length dev clips."""
    from lhotse import CutSet
    import k2
    pool = {}
    features, labels = [], []
    for cut in CutSet.from_jsonl_lazy(run/'dev.cuts.jsonl.gz'):
        audio = cut.load_audio()
        x = torch.as_tensor(extractor.extract(audio, 16000))
        text = cut.supervisions[0].text
        if len(x) not in pool:
            pool[len(x)] = (x, text)
            continue
        other, ref = pool.pop(len(x))
        if ref == text:
            continue
        features.extend([x, other])
        labels.extend([sp.encode(t, 'ca') for t in (text, ref)])
        if len(features) >= 2*pairs:
            break
    if not features:
        raise ValueError("No matched durations")
    totals = [0., 0.]
    frames = 0
    for i in range(0, len(features), 8):
        group = features[i:i+8]
        lengths = torch.tensor(list(map(len, group)), device=device)
        frames += (lengths // params.subsampling_factor).sum().item()
        padded = torch.nn.utils.rnn.pad_sequence(group, batch_first=True, padding_value=-23.).to(device)
        model._v5_lang = torch.zeros(len(group), dtype=torch.long, device=device)
        model._v5_mask = torch.zeros(len(group), params.vocab_size, device=device)
        for swap in (0, 1):
            y = k2.RaggedTensor([labels[i + (j ^ swap)] for j in range(len(group))])
            simple, pruned, *_ = model(x=padded, x_lens=lengths, y=y,
                                      prune_range=params.prune_range,
                                      am_scale=params.am_scale, lm_scale=params.lm_scale)
            totals[swap] += (simple * params.simple_loss_scale + pruned).item()
    print(json.dumps(dict(clips=len(features), correct=totals[0]/frames,
                          swapped=totals[1]/frames)), flush=True)
    # Compare exactly the same valid frames in unrelated equal-length clips.
    # Restore the seed only in this disposable diagnostic model.
    from safetensors.torch import load_file
    for source in ('trained', 'seed'):
        if source == 'seed':
            weights = load_file(run/('initial.safetensors' if (run/'initial.safetensors').exists()
                                      else 'encoder.safetensors'))
            for key in ('encoder_embed', 'encoder'):
                getattr(model, key).load_state_dict({
                    k[len(key)+1:]: v for k, v in weights.items() if k.startswith(key+'.')
                })
            if 'lang_embed.weight' in weights:
                model.lang_embed.weight.copy_(weights['lang_embed.weight'])
            else:
                model.lang_embed.weight.zero_()
        similarity = []
        for i in range(0, len(features), 8):
            group = features[i:i+8]
            lengths = torch.tensor(list(map(len, group)), device=device)
            padded = torch.nn.utils.rnn.pad_sequence(group, batch_first=True, padding_value=-23.).to(device)
            model._v5_lang = torch.zeros(len(group), dtype=torch.long, device=device)
            encoded, sizes = model.forward_encoder(padded, lengths)
            for j in range(0,len(group),2):
                n = int(sizes[j])
                similarity.append(torch.nn.functional.cosine_similarity(
                    encoded[j,:n],encoded[j+1,:n],dim=-1).mean().item())
        print(json.dumps(dict(encoder=source, mean_cosine=sum(similarity)/len(similarity))),flush=True)


@torch.inference_mode()
def decode(model, features, context, beam):
    device = features.device
    model._v5_lang = torch.zeros(1, dtype=torch.long, device=device)
    encoded, lengths = model.forward_encoder(features[None], torch.tensor([len(features)], device=device))
    enc = model.joiner.encoder_proj(encoded[0, :lengths.item()])
    # Modified RNN-T beam search with at most one new token per frame.
    start = tuple([-1] * (context - 1) + [0])
    paths = {start: 0.0}
    top_nonblank = 0.
    import numpy as np
    for frame in enc:
        histories = list(paths)
        y = torch.tensor([h[-context:] for h in histories], device=device)
        dec = model.decoder(y, need_pad=False)[:, 0]
        logits = model.joiner.output_linear(torch.tanh(frame + model.joiner.decoder_proj(dec)))
        scores = logits.log_softmax(-1)
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite joiner scores")
        top_nonblank = max(top_nonblank, scores[0, 1:].max().exp().item())
        values, tokens = scores.topk(beam)
        candidates = {}
        for prefix, ids, vs in zip(histories, tokens.tolist(), values.tolist()):
            for token, value in zip(ids, vs):
                key = prefix + (token,) if token else prefix
                candidates[key] = np.logaddexp(candidates.get(key, -np.inf), paths[prefix] + value)
        paths = dict(sorted(candidates.items(), key=lambda x: -x[1])[:beam])
    return next(iter(paths))[context:], top_nonblank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--beam', type=int, default=4)
    parser.add_argument('--chunk', type=int, default=-1)
    parser.add_argument('--pairs', type=int, default=0)
    args = parser.parse_args()
    run = args.run.resolve()
    state = json.loads((run/'training_status.json').read_text())
    training = Path(state['upstream'])/'train'
    sys.path[:0] = [str(training/'zipformer_v9a'), '/opt/icefall', str(training/'support'), str(training/'support/tdt')]
    os.environ.update(json.loads((run/'experiment/launch.json').read_text())['environment'])
    from train import get_model
    from icefall.utils import AttributeDict
    from v5tok import Tokenizer
    sp = Tokenizer(run/'tokenizer')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    params = AttributeDict(checkpoint)
    model = get_model(params)
    model.lang_embed = torch.nn.Embedding(*checkpoint['model']['lang_embed.weight'].shape)
    model.load_state_dict(checkpoint['model'], strict=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()
    model.encoder._force_chunk = (args.chunk, 128 // args.chunk if args.chunk > 0 else -1)
    extractor = Fbank(FbankConfig(num_mel_bins=80))
    if args.pairs:
        return paired_loss(model, sp, params, run, extractor, device, args.pairs)
    sources = {}
    for name in ('fleurs_ca_test_400','openslr69_ca_eval_400'):
        root = Path(state['eval']['datasets'])/name
        records = json.loads((root/'manifest.json').read_text())['records']
        start = 30 if len(records) >= 30 + args.samples else 0
        sources[name] = [(root/r['audio'],r['reference']) for r in sorted(records,key=lambda x:x['duration_s'])[start:start+args.samples]]
    from lhotse import CutSet
    from itertools import islice
    for split in ['dev','train']:
        cuts = CutSet.from_jsonl_lazy(run/f'{split}.cuts.jsonl.gz')
        sources[split] = [(c.recording.sources[0].source,c.supervisions[0].text) for c in islice(cuts,args.samples)]
    for name, clips in sources.items():
        for path, ref in clips:
            audio = Recording.from_file(path).resample(16000).load_audio()
            x = torch.as_tensor(extractor.extract(audio,16000),device=device)
            ids, peak = decode(model,x,params.context_size,args.beam)
            text = ''.join(sp.pieces[i] for i in ids).replace('▁',' ').strip()
            print(json.dumps(dict(dataset=name, path=str(path),ref=ref,text=text,peak=peak),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
