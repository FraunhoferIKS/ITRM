from anomrl.algos.detectors.ae_detectors import PredAEDetector
from anomrl.algos.models.latent_dynamics import LatentDynamicsModel, LatentRecurrentDynamicsModel


class LdmDetector(PredAEDetector):
    model_class = LatentDynamicsModel


class LrdmDetector(PredAEDetector):
    model_class = LatentRecurrentDynamicsModel
