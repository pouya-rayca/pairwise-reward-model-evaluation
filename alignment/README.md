# When do comparison labels identify a policy?

A policy can predict every observed comparison perfectly in expectation and still put most of its mass on the wrong answers. This experiment separates two possible causes of poor policy value, missing comparisons and corrupted labels. A finite action set makes the best achievable value and the cost of each learned policy exactly computable.

## Run it

From the repository root with NumPy and SciPy installed, run

```sh
python -m alignment fit alignment/example.json
python -m alignment study --seed 715 --repeats 24 > study.json
python -m pytest -q alignment/tests
```

The example has two prompts and four candidate answers per prompt. For the second prompt, answers 0 and 1 are compared with each other, as are 2 and 3. No preference label connects those groups. Inspect `support.components` before interpreting the policy.

| JSON field | Meaning |
| --- | --- |
| `reference` | Matrix of strictly positive baseline action probabilities, one normalized row per prompt |
| `counts` | Integer rows `[prompt, left, right, left_wins, total]` with zero-based indices, distinct actions and positive totals. Repeated pairs accumulate evidence |
| `beta` | Positive KL cost per nat, default 1 |
| `penalty` | Positive quadratic coefficient on scores, default 0.1 |
| `flip_rate` | Assumed independent probability of flipping a label, from zero inclusive to 0.5 exclusive, default zero |
| `rewards` | Optional latent rewards for diagnostic evaluation only, same shape as reference |

The fit command returns policy probabilities, fitted scores, optimizer diagnostics and the support graph. Remove `rewards` to fit real grouped observations without an oracle. The input assumes each prompt has the same number of available choices. Do not pad missing choices with zero reference mass.

## Objective and coordinates

For one prompt let $q$ denote the reference distribution. In score coordinates the categorical policy is

$$
\pi_s(a) = \frac{q(a) \exp(s_a/\beta)}{\sum_b q(b) \exp(s_b/\beta)}.
$$

The [direct preference optimization](https://arxiv.org/abs/2305.18290) logit for actions $i,j$ is $\beta[\log(\pi_s(i)/q(i))-\log(\pi_s(j)/q(j))]=s_i-s_j$. The partition function cancels. In this unconstrained family changing beta changes how concentrated the resulting policy is while leaving the score fit unchanged. Neural policies with shared parameters need not have this property.

For a logit $d$, the predicted clean win probability is $p=\sigma(d)$. Independent symmetric label flips at rate $f$ produce observed probability $u=f+(1-2f)p$. With $w$ left wins in $n$ trials the optimizer minimizes

$$
\mathcal L(s)=\sum_e [-w_e\log u_e-(n_e-w_e)\log(1-u_e)] + \frac{\lambda}{2}\|s\|_2^2.
$$

Each observation contributes $(1-2f)p(1-p)[(n-w)/(1-u)-w/u]$ at the left endpoint and its negative at the right. For clean labels this simplifies to $np-w$. The code evaluates both tails separately for numerical stability. The likelihood is summed, so the same penalty has less influence with more observations.

For $f=0$ the positive penalty makes the loss strictly convex. For $f>0$ the likelihood can be nonconvex. We run L-BFGS-B from zero and from the clean fit and keep the lower converged objective. This gives no guarantee of global optimality. The reported gradient norm is the largest absolute coordinate at the selected solution.

## Why the support graph matters

Adding a constant to all scores in one connected component leaves every observed logit unchanged. With $k$ components there are $k-1$ free offsets after removing the global shift. The penalty centers each component separately, which selects a mass allocation without evidence about these offsets. For example, with a uniform reference and two disjoint pairs, rewards $(0,0,0,0)$ and $(0,0,5,5)$ give exactly the same observed label law. At beta 1 the optimal mass on the second pair changes from 50% to over 99%.

For known synthetic rewards $r$ the maximum of $J(\pi)=\mathbb E_\pi[r]-\beta D_{KL}(\pi\Vert q)$ is attained by $\pi_r$. Substituting its log probabilities gives

$$
J(\pi_r)-J(\pi_s)=\beta D_{KL}(\pi_s\Vert\pi_r).
$$

Every evaluation computes both sides and checks agreement. Utility averages prompts equally. Pairwise metrics instead average every unordered pair over every prompt, including unobserved edges. The clean label law is Bradley–Terry with reward differences as logits. Excess Brier score averages squared probability error relative to that law. Reliability bins group predicted winner confidences in ten equal intervals from 0.5 to 1. Expected accuracy uses the true probability of the predicted winner with random tie decisions. ECE averages absolute within-bin confidence errors weighted by pair count. An empty identifiability stratum returns JSON null.

## Fixed-budget stress study

Each independent world has six prompts and six actions. Reference logits are independent standard normals. Within each group of three, normal rewards with standard deviation 0.6 are centered and shifted by +1.2 or −1.2, with opposite shifts and a random group ordering per prompt. This construction deliberately gives the unobserved contrasts high value.

Every design spends 300 labels per prompt. The disconnected design allocates 50 to each of six within-group pairs. The bridge design moves one label from each pair onto a single cross-group edge between actions 2 and 3. Complete coverage allocates 20 to each of all 15 pairs. The designs share latent rewards, reference probabilities, label draws and flip uniforms within a world.

Mean regret from the command above at beta 0.8 and penalty 0.1 is shown below. Lower values are better. The last column estimates corrected minus ordinary regret with its paired Monte Carlo standard error across 24 worlds.

| Design | Clean | 25% flips, ordinary | 25% flips, known rate | Paired difference ± SE |
| --- | ---: | ---: | ---: | ---: |
| Disconnected | 0.6378 | 0.6839 | 0.6912 | +0.0073 ± 0.0184 |
| Bridge | 0.0603 | 0.3480 | 0.3108 | −0.0372 ± 0.0141 |
| Complete | 0.0215 | 0.2618 | 0.1058 | −0.1560 ± 0.0095 |

Moving just six labels onto the bridge sharply reduces clean regret here. Knowing the corruption rate helps most under complete coverage. In that case expected pair accuracy moves only from 0.7831 to 0.7865 at 25% flips, while regret falls by 0.1560. Ranking alone misses the effect on policy concentration.

These estimates concern the chosen generator. The known-rate condition assumes access to the true corruption mechanism. Real raters may disagree systematically, and a weak bridge may connect nearly deterministic pairs with very little information. The experiment evaluates the same prompts used for training and says nothing about unseen-prompt transfer.
