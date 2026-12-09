# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
from .ae_detectors import *
from .base_detector import *
from .dino_detectors import *
from .dreamer_detector import *
from .img_knn_detector import *
from .itrm_detector import *
from .ldm_detectors import *
from .prednet_detector import *

try:
    from .clip_detectors import *
except ImportError:
    pass
