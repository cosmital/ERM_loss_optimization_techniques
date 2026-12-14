# Predicting risk while leaving the mean vector latent

For a binary label $Y\in\{-1,1\}$ and a feature vector $X\in\mathbb R^p$, fit a convex training loss $\ell_s$ on $s$ independent pairs from a common distribution, without an intercept. With ridge strength $\lambda>0$, the empirical fit and its expected test risk are

$$
\widehat\theta_s=\arg\min_\theta\left\{\frac{1}{s}\sum_{i=1}^s\ell_s(Y_i X_i^\top\theta)+\frac{\lambda}{2}\|\theta\|^2\right\},\qquad
R_s=\mathbb E\, H(YX^\top\widehat\theta_s).
$$

The expectation includes the training sample and a fresh test pair. For a loss chosen from calibration data, consider the independent target fit with that choice held fixed. We compare training losses using a common test loss $H$. Throughout the MNIST study it is $H(u)=\log(1+e^{-u})-\log 2$, zero at zero. A negative value means improvement over predicting a zero margin.

**What is observable?** A fit on a calibration fold of size $m$ yields validation margins $u_i=Y_i X_i^\top\widehat\theta_m$. We want $R_n$ for $n\ge m$. Even averaging many validation losses would usually give the wrong target size. Our strategy changes the training loss so that the unknown signal agrees across sizes, then corrects for the extra variability of the smaller fit.

## 1. Population equations

Assume the high-dimensional score approximation applies on a stable, uniquely identified solution branch. The model for the test margin is

$$
U_s=YX^\top\mu_s+\alpha_s Z,\qquad Z\sim N(0,1),\qquad R_s\approx\mathbb E H(U_s).
$$

Here $Z$ is independent of the test pair, $\mu_s$ represents the mean coefficient and $\alpha_s^2$ the variance due to fitting. Both depend on the unknown population. We allow $\mathbb E[X\mid Y]\ne 0$. A simultaneous independent fair sign change of $(X,Y)$ preserves every signed margin and centers the features. We use the covariance $C=\mathbb E[XX^\top]$ of that representation. The algebra below assumes finite second moments, positive nondegenerate scalar solutions and sufficient regularity for differentiation under expectations. These conditions alone do not establish the score approximation for a particular dataset.

For a scale $\kappa_s>0$ define the derivative of the Moreau envelope and a Gaussian averaging operator by

$$
g_s(u)=\frac{d}{du}\min_w\left\{\ell_s(w)+\frac{(u-w)^2}{2\kappa_s}\right\},
\qquad P_v f(u)=\mathbb E_Z f(u+\sqrt v Z).
$$

The ridge population equations used here, with effective curvature $\nu_s$ and $B_s=C(C+\lambda I/\nu_s)^{-1}$, are

$$
\begin{aligned}
\lambda\mu_s&=-\mathbb E[YXg_s(U_s)], & \nu_s&=\mathbb E g_s'(U_s),\\
s\kappa_s\nu_s&=\operatorname{tr} B_s, &
s\alpha_s^2\nu_s^2&=\operatorname{tr}(B_s^2)\,\mathbb E[g_s(U_s)^2].
\end{aligned}
$$

The first equation follows by differentiating the population objective in $\mu$. Gaussian integration by parts in the fluctuation variable gives the curvature equation. The remaining equations follow by differentiating its ridge trace term and eliminating the squared dual amplitude. See the [population theory](https://proceedings.mlr.press/v306/yaakoubi26a.html) for background. The statistical substitutions below are research proposals.

## 2. One identity removes the vector equation

Write $t=m/n$, $A=\alpha_m^2$ and $D=\operatorname{tr}(B_m^2)/(m\nu_m^2)$. Seek a target loss satisfying

$$
\boxed{g_n=P_d g_m,\qquad \alpha_n^2=A-d,\qquad \kappa_n=t\kappa_m,\qquad 0\le d\le A.}
$$

Gaussian variances add. For **every** value of the unknown signed signal,

$$
P_{A-d}g_n=P_{A-d}P_dg_m=P_Ag_m,\qquad
P_{A-d}g_n'=P_Ag_m'.
$$

Thus substituting $\mu_n=\mu_m$ into the target equations reproduces the calibration vector equation and gives $\nu_n=\nu_m$. Now $B_n=B_m$, which explains the change in $\kappa$. No coordinate of either mean vector has to be recovered. This equates the population signals. The empirical fits still fluctuate and need not agree.

The remaining variance equation is scalar. Define $S_d=YX^\top\mu_m+\sqrt{A-d}Z$ and $M(d)=\mathbb E[(P_dg_m)(S_d)^2]$. Then

$$
F(d)=d-A+tD M(d)=0.
$$

For $t<1$, $F(0)=-(1-t)A$ and $F(A)\ge 0$. Differentiating the two Gaussian averages using $\partial_v P_v f=P_v f''/2$ gives

$$
M'(d)=-\mathbb E[((P_d g_m')(S_d))^2],\qquad
F'(d)\ge 1-t\frac{\operatorname{tr}(B_m^2)}{\operatorname{tr} B_m}\ge 1-t.
$$

This uses $0\le g_m'\le 1/\kappa_m$ and $\mathbb E[(P_d g_m')(S_d)]=\nu_m$. Hence the population gap is unique. For $m=n$ use $d=0$. The next two steps make the scalar computation accessible without observing $S_d$.

## 3. Estimate scalars from the calibration folds

Use five equal validation folds. For fitting and validation feature matrices $F,V$ with $m,v$ rows and auxiliary penalty $r>0$, compute

$$
K=(F^\top F+mrI)^{-1}F^\top,\qquad
h=1-\operatorname{tr}(FK)/m,\qquad q=\|VK\|_F^2/v.
$$

Here $F$ denotes a matrix. Average $h,q$ over folds and use the following plug-in approximations to the population trace quantities

$$
\widehat\nu=\lambda h/r,\qquad
\widehat\kappa_m=(1-h)/\widehat\nu,\qquad
\widehat D=\frac{q}{(1+q)\widehat\nu^2}.
$$

For the current trial loss, fit each training fold and pool its held-out signed margins. Bars below average over those margins. Choose $r$ so that $\widehat\nu=\overline{g_m'(u)}$ and set $\widehat A=\widehat D\,\overline{g_m(u)^2}$. Each scalar trial can require new empirical fits. [The solver](../calibration/folds.py) uses the full Gram spectrum, and computes the margins directly. It never estimates a population signal subspace. The same data are reused for the scalar solve and evaluation, so the forecast can have finite-sample bias.

## 4. Construct a nonlinear target loss

In `method="matched"`, choose $b>0$ and set $g_b(u)=-\Phi(-u/b)$, where $\Phi$ is the standard normal CDF. Let $\phi$ denote its density. For $0\le k<b\sqrt{2\pi}$, recover a convex loss by the increasing change of variable

$$
w=u-k g_b(u),\qquad
\ell_{b,k}(w)=b\phi(u/b)-u\Phi(-u/b)-\tfrac{k}{2}g_b(u)^2+\text{constant}.
$$

Choose the constant to make the loss zero at zero. Differentiating gives $\ell_{b,k}'(w)=g_b(u)$, hence its Moreau derivative at scale $k$ is $g_b$. Since $P_dg_b=g_{\sqrt{b^2+d}}$, the exact forward construction within the population equations is

$$
\ell_m=\ell_{b,\kappa_m},\qquad \ell_n=\ell_{\sqrt{b^2+d},\,t\kappa_m}.
$$

For $0\le d\le b^2$, use the standard bivariate normal CDF with correlation $-d/b^2$ to solve

$$
\widehat M(d)=\overline{\Phi_2(-u/b,-u/b;-d/b^2)},\qquad
d-\widehat A+t\widehat D\,\widehat M(d)=0,\qquad
0\le d\le \min(\widehat A,b^2).
$$

**Why this works.** Under matching, $U_m$ has the law of $S_d+\sqrt d Z'$ with independent standard normal $Z'$. Take two centered Gaussian variables independent of this pair, each with variance $b^2$ and with covariance $-d$. Adding the same $\sqrt d Z'$ to both makes them independent with variance $b^2+d$. Given $S_d$, the probability that both sums are below $-S_d$ is $g_{\sqrt{b^2+d}}(S_d)^2$. Averaging gives exactly $M(d)$. The bound $d\le b^2$ is needed for this particular covariance construction.

The calibration solve is shared across target sizes. The target training loss depends on $n$ and the calibration data. Its parameters are returned as `bn` and `kn`. The population identity does not guarantee exact matching after substituting empirical quantities.

## 5. Keep the target logistic loss fixed

In `method="fixed"`, the target training loss is ordinary logistic. Inverting Gaussian smoothing for a prescribed target is harder. The algorithm approximates it with a calibration loss $b\log(1+\exp((c-u)/b))$ up to a constant. The CDF $1+g_m$ has quantile $c+b\log(p/(1-p))-\kappa_m(1-p)$ for $0<p<1$. Matching its first two moments after convolution with a normal of variance $d$ to those of $1+g_n$ gives

$$
c=\frac{\kappa_m-\kappa_n}{2},\qquad
\frac{\pi^2 b^2}{3}+b\kappa_m+\frac{\kappa_m^2}{12}+d
=\frac{\pi^2}{3}+\kappa_n+\frac{\kappa_n^2}{12}.
$$

For the forward match, Jensen's inequality gives $\nu_m^2\le -M'(d)\le\mathbb E[g_m'(U_m)^2]$. Integrating yields

$$
\frac{(1-t)A}{1-tD\nu_m^2}\le d\le
\frac{(1-t)A}{1-tD\,\mathbb E[g_m'(U_m)^2]}.
$$

Use the midpoint of the estimated bounds and solve jointly for $r,b$ at each target size. **The midpoint and two-moment match are approximations.** They can leave signal drift, and a feasible numerical root need not exist. The returned `status` records failures. At $n=m$ the code directly evaluates ordinary five-fold CV.

## 6. Correct the validation risk

Under exact matching $U_m$ has the law of $U_n+\sqrt d Z'$ with independent noise. For the common shifted logistic criterion, Gaussian noise attenuates the cosine at frequency $\omega$ by $e^{-d\omega^2/2}$. The Fourier transform of $H''$ is $\pi\omega/\sinh(\pi\omega)$. Together these give the truncated estimator

$$
\widehat R_n=-\frac{\bar u}{2}+
\int_0^T\frac{1-e^{\widehat d\omega^2/2}\overline{\cos(\omega u)}}{\omega\sinh(\pi\omega)}\,d\omega,\qquad
T=\min\{12,\sqrt{\log(n_{\rm cal})/\widehat d}\}.
$$

For zero gap use $\overline{H(u)}$. The cutoff limits amplification to $\sqrt{n_{\rm cal}}$. With exact matching and true population inputs the omitted tail is at most $4e^{-\pi T}/(\pi T(1-e^{-2\pi T}))$. Sampling, estimating the scalars and approximate matching introduce additional errors. See [transfer.py](../calibration/transfer.py) for the implementation.

### A squared-loss check

For training and evaluation by $(1-u)^2$, `method="square"` solves $2r[1-t(1-h)]=\lambda h$ separately for each fitting fold. The calibration loss is scaled by $\lambda/(2r)$, so its fit is ridge regression with auxiliary penalty $r$. The forecast averages $\overline{(1-u)^2}/[1+(1-t)q]$ across folds. This returns ordinary mean squared error and must be kept separate from the shifted logistic comparisons.
