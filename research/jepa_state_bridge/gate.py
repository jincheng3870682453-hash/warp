"""Optional first-reappearance gate. Needs one extra old z only while blind."""
import torch
from .bridge import State,Stream


def correct(b,pre,anchor,code):
    """Compare two k-step predictions at the instant the observation becomes available."""
    fresh=b.see(pre,code)
    predicted=b.tick(pre).z
    miss=(fresh.z-predicted).square().mean(-1)
    stay=(fresh.z-anchor).square().mean(-1)
    reset=miss>stay
    memory=torch.where(reset[:,None],torch.zeros_like(fresh.memory),fresh.memory)
    return State(fresh.z,memory),reset


class GuardedStream(Stream):
    def __init__(self,model,bridge):
        super().__init__(model,bridge)
        self.reset()

    def reset(self):
        super().reset()
        self.anchor=None
        self.last_reset=None

    @torch.no_grad()
    def push(self,image):
        self.last_reset=None
        if image is None and self.state is not None and self.anchor is None:
            self.anchor=self.state.z
        if image is None or self.anchor is None:
            return super().push(image)
        if image.shape!=(len(self.state.z),1,64,64):
            raise ValueError('unexpected reappearance shape')
        self.state,self.last_reset=correct(self.bridge,self.state,self.anchor,self.model.encode(image))
        self.anchor=None
        return self.bridge.read(self.state)
