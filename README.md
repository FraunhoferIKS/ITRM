# Imagining Trajectories for Anomaly Detection in Reinforcement Learning from Images (ITRM)



### Installation

- Recommended python version: 3.10
- Recommended OS: Ubuntu 24.04
- Recommended Hardware: Nvidia-GPU with at least 24GB of GPU-Memory, e.g.  RTX 3090 or later

we recommend using [uv](https://docs.astral.sh/uv/). If you don't have it, install it with: 

    $ curl -LsSf https://astral.sh/uv/install.sh | sh



## Usage

#### Get the data


download the Anomaly-Gym datasets [here](https://huggingface.co/datasets/Fraunhofer-IKS/Anomaly-Gym), e.g. via command line:

    hf download Fraunhofer-IKS/Anomaly-Gym --repo-type dataset --local-dir data/Anomaly-Gym-Datasets
    

after downloading, the data folder should look like this:

```
./data
└── Anomaly-Gym-Datasets
    ├── CAR-LaneKeep
    ├── MJC-CartpoleSwingup
    └── ....
```

# Training and evaluating detectors

 For simplicity, we train and evaluate in one single script(`src/anomrl/exp/eval/train_eval_detector.py`):

```bash
uv run train_eval data.env_id=SAP-Goal0 detector=itrm 
```


- see `src/anomrl/exp/eval/train_eval_detector.py` for more details

- see `src/anomrl/exp/eval/cfgs` for all available options and configurations.
