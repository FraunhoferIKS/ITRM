# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
from anomrl.algos.detectors.ae_detectors import PredAEDetector
from anomrl.algos.models.latent_dynamics import LatentDynamicsModel, LatentRecurrentDynamicsModel


class LdmDetector(PredAEDetector):
    model_class = LatentDynamicsModel


class LrdmDetector(PredAEDetector):
    model_class = LatentRecurrentDynamicsModel
