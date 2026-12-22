from __future__ import annotations
from .outcomes import ConditionalHOAModel
from .transitions import JointTransitionModel
from .win_probability import MonotoneWinModel
from .core import dataclass, pd


@dataclass
class ModelBundle:
    win: MonotoneWinModel
    hoa: ConditionalHOAModel
    transitions: JointTransitionModel
    validation: dict
    validation_win_predictions: pd.DataFrame | None = None
    validation_hoa_predictions: pd.DataFrame | None = None

    def predict_frames(self, frame):
        return {"win": self.win.predict_frames(frame), "hoa": self.hoa.predict_frames(frame)}
