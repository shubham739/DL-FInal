# Experiments

Every experiment, with its question, answer and main caveat. Accuracies are on the test set, as
mean ± 95% t-interval over seeds; differences are paired by seed. The full tables are in
[results/summary.md](../results/summary.md), and the commands in [reproduce.md](reproduce.md).

## Planned experiments

| Name | Question | Answer |
|---|---|---|
| `main` | Does fusion work, and does it beat averaging weights? | Yes: 78.6 ± 3.7 against 75.0 ± 3.1 |
| `static` | Does more digit-like static help? | No: uniform 78.6, Gaussian 76.2, blurry 57.1, strokes 38.5 |
| `aux` | How many meaningless outputs are needed? | About ten: 42.6 with 1, 74.0 with 10, 78.2 with 30 |
| `width` | Do wide networks behave like the weight average? | Unresolved: students fall behind at 1,024 units |
| `liar` | Does one teacher's lie (8s are 3s) travel through static? | Only with enough weight: 2.4% of 8s at a 25% share, 66.5% at 50% |
| `unteach` | Can static add a skill, or remove one? | Hardly in this setup: digits 5–9 stay at 94.9% |
| `match` | Which part of the random start must be shared? | Both: output layers alone give 51.2, body alone 9.7 (one teacher) |

## Follow-ups

These were designed after seeing earlier results.

| Name | Question | Answer |
|---|---|---|
| `confirm` | Does the main comparison hold on 30 fresh seeds? | Yes: +6.8 ± 2.0 over inner layers, but only +2.3 ± 2.2 over all weights |
| `ensemble` | What would a perfect imitation reach? | 81.4 ± 1.5, against 77.5 ± 2.0 for the student |
| `order` | Does the loss breakdown depend on its order? | Partly: splitting knowledge costs 9.6 or 13.2 points, the largest share both times |
| `split` | Does it matter which digits each teacher learns? | Look-alikes together: −1.6 ± 5.1. Even and odd: −7.0 ± 5.1 |
| `repair` | Is the gap only a constant bias towards one half? | No: the best constant raises 76.6 only to 77.9 |
| `fit` | Did each student match its target? | On static yes (97%). A student trained on real digits matches digits but not static |
| `budget` | Are the widest students under-trained? | Not only: 75.0 with four times the steps, weight average 83.2 |
| `frozen` | Does fusion need the student's own meaningless layer to train? | With 30 outputs the lead over all weights vanishes without it. With 300 it is about 4 points either way |
| `forget` | Why does unteaching fail? | Trainable layer and too few outputs. Fixing both: 5–9 falls from 95.0 to 62.8 ± 10.4 |
| `fashion` | Do the results hold on Fashion-MNIST? | The comparisons do; accuracy is only 59.2 ± 3.1 |
| `modest` | Do teachers that recognise foreign digits help? | Yes, with few images: +5.7 ± 0.9 at 1%. All images: −4.4 ± 5.0 |
| `modest_fashion` | The same on Fashion-MNIST | +16.4 ± 3.8 at 1%. No clear lead over weight averaging from 10% on |

## Names used in the results

| Arm | Meaning |
|---|---|
| `fusion` | Student of both teachers, trained on static |
| `student_full`, `student_of_average` | Student of one full teacher, or of the averaged network |
| `weight_average`, `body_average` | Average of all weights, or of the inner layers only |
| `ensemble_initial_head`, `ensemble_own_heads` | Mean features read by the initial digit layer, or mean of the teachers' own digit outputs |
| `ensemble_joined` | Teacher A's outputs for 0–4 next to teacher B's for 5–9 |
| `fusion_real_digits`, `fusion_other_start` | Fusion on unlabelled digits, or from a different random start |

| Column | Meaning |
|---|---|
| `acc`, `acc_0_4`, `acc_5_9` | Accuracy on all classes, or on one half of them |
| `acc_half_given` | Accuracy when choosing only among the five classes of the correct half |
| `fit_static`, `fit_digits` | Share of the requested change made in the meaningless outputs |
| `fit_digit_outputs` | Share of the requested change made in the digit outputs |

In `modest`, `teachers` is `default`, `longer` (twice the training) or the share of foreign images.
Share 0.0 is a control: the changed loss without any foreign image.
