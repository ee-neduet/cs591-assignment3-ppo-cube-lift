# AI Usage Disclosure

This disclosure covers AI assistance with the experimental workflow, code, and submission documentation.

## Tools Used

| Tool | What it helped with |
|---|---|
| Claude Sonnet (cloud) | Helped me compare simulation environments for industrial robotics tasks and identify a robosuite version compatible with my MuJoCo setup. I chose robosuite and Stable-Baselines3 for the project. |
| Qwen3.8-27B (local) | Helped me split my working Jupyter notebook into Python scripts, revise `LiftTuned` and its reward shaping, add periodic evaluation during training, and develop JSON output and plotting code. |
| Perplexity (cloud) | Helped me check my work against the assignment criteria, identify discrepancies in the code and documentation, inspect a saved checkpoint, interpret experimental results, and revise submission documentation. |

## Files and Sections Influenced by AI

I initially built the cube-lift environment, PPO training and evaluation workflow, and live rendering independently in a Jupyter notebook. After training a model and observing its behavior in the simulator, I used AI to help refactor and improve the working implementation.

- `lift_env.py`: Refactored the environment code and iterated on `LiftTuned` and the reward terms for approaching, grasping, and lifting the cube.
- `train.py` and `evaluate.py`: Split the training and evaluation workflow into scripts, added a callback for periodic evaluation during training, and developed JSON result output.
- `collect_and_plot.py`: Developed plotting functions and improved experimental visualizations.
- `README.md`, `run-manifest.csv`, and `ai-use.md`: Drafted README revisions, reviewed manifest entries against the run listing, and organized this disclosure.
- Google Gemini image creation tool helped me create visualizations for presentation slides.

## How Output Was Tested and Corrected

Before refactoring, I trained the original notebook implementation and inspected a live render to check the robot’s behavior.

## Verification of Mathematical and Experimental Claims

I checked the final-return comparisons against the saved per-seed results and condition summaries. For each condition, each seed’s mean final return was based on 20 evaluation episodes. The reported standard deviation was calculated across the five seed means, not across the 100 individual episodes. I kept final performance separate from learning speed.
