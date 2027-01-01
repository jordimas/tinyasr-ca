"""Bound host RAM during backpropagation on long recordings."""
import logging
import tempfile

import torch


def bounded_offload(limit=6 * 1024**3):
    retained = 0
    logged = False

    def pack(tensor):
        nonlocal retained, logged
        size = tensor.numel() * tensor.element_size()
        if tensor.device.type == "cpu":
            return tensor.device, tensor.detach()
        if retained + size <= limit or size < 1024 * 1024:
            retained += size
            return tensor.device, tensor.detach().cpu()
        if not logged:
            logging.info("Spilling long-recording activations to temporary storage")
            logged = True
        # The graph owns each anonymous file until the last backward read.
        file = tempfile.TemporaryFile(dir="/job")
        torch.save(tensor.detach().to("cpu", memory_format=torch.contiguous_format), file)
        file.flush()
        return tensor.device, file

    def unpack(saved):
        device, data = saved
        if not isinstance(data, torch.Tensor):
            data.seek(0)
            data = torch.load(data, map_location="cpu", weights_only=True)
        return data.to(device)

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)
