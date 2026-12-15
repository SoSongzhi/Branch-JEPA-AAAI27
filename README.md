# Branch-JEPA

**Branch-JEPA: Finite-Support Predictive Distributions for JEPA World Models**

**AAAI 2027 · Main Technical Track** · [Camera-ready PDF](Branch-JEPA.pdf) · [arXiv:2607.05238](https://arxiv.org/abs/2607.05238) · [PyTorch example](branch_jepa.py)

Zhi Song, Ximing Xing, Zhenchao Tang, Hanbo Huang, Jiehui Huang, Weilong Yan, Tianxu Lv, Minghao Yang, Zhongzheng Niu, Fan Xu, Bing He, Lusheng Wang, Jianhua Yao

## What gets lost at a fork?

An encoder can distinguish one intersection from another and still leave a predictor with a hard question. Will this driver turn or continue straight? When both outcomes fit the same history, squared-error regression with a single output targets the conditional mean. That mean can fall between the plausible futures. The input representation can remain informative even when the prediction loses the separate modes.

Branch-JEPA keeps several next states in latent space. A router gives each state a weight using only the observed context. One shared decoder maps each state to a trajectory. The model can also use each state directly for the next prediction.

![The online encoder feeds parallel predictors and a context router. All branches share the decoder. A moving-average target encoder supplies training targets.](architecture.png)

*The diagram shows four example branches. The main Argoverse 2 experiment uses six.*

## One start, six observed destinations

![Empirical PointMaze frequencies, a single prediction and the Branch-JEPA WTA readout on the same grid.](pointmaze.png)

In this PointMaze-Teleport training example, 324 two-step transitions from the same cell reached six destinations. The model received no action input. Single-Branch JEPA picked the most frequent cell. The four highest-weight branches of the eight-branch WTA model landed on the four most frequent cells.

The model missed both rarer destinations. It assigned 44.4% of its mass to a cell that accounted for 35.5% of transitions. Recovering a mode and estimating its frequency are separate problems. The green profiles show the same empirical reference in both prediction panels.

## Run the prediction core

Use Python 3.10+ with PyTorch. The demo runs on CPU with synthetic encoded inputs. It needs no dataset or checkpoint.

```sh
python -m pip install "torch>=2.4"
python branch_jepa.py
python -m unittest -v test_branch_jepa
```

- **Winner-take-all (WTA)** selects the closest complete trajectory. That branch receives the prediction loss. The router learns its index.
- **Full-set training** scores all states and weights jointly with the Energy Score in latent and trajectory space.

Both models return all branches at inference. In the supplied batch, one latent prediction per scene receives a direct prediction gradient under WTA and all six do under full-set training. The example starts after encoding. It covers the predictor, router, shared decoder and prediction losses. The dataset pipelines, encoders, reconstruction term and full training runs are outside this example.

## Where to branch

The first two rows hold the loss, six outputs and downstream parameter count fixed. The last row adds latent Energy Score. Lower trajectory Energy Score is better.

| Argoverse 2 validation | Trajectory ES (m) |
|---|---:|
| Branch in the decoder | 2.1142 |
| Branch in the predictor | 2.0811 |
| Branch in the predictor and add latent ES | 2.0766 |

Mean over five seeds and 24,988 validation scenes. The [AAAI-27 camera-ready manuscript](Branch-JEPA.pdf) includes the updated author list, figures and comparisons. Earlier arXiv versions differ.

## Citation

```bibtex
@inproceedings{song2027branchjepa,
  title = {{Branch-JEPA}: Finite-Support Predictive Distributions for {JEPA} World Models},
  author = {Song, Zhi and Xing, Ximing and Tang, Zhenchao and Huang, Hanbo and
            Huang, Jiehui and Yan, Weilong and Lv, Tianxu and Yang, Minghao and
            Niu, Zhongzheng and Xu, Fan and He, Bing and Wang, Lusheng and Yao, Jianhua},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027},
  note = {Accepted},
  url = {https://arxiv.org/abs/2607.05238}
}
```

Paper and Figures 1 and 3 by Song et al., *Branch-JEPA*, AAAI-27. © 2027 Association for the Advancement of Artificial Intelligence. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
