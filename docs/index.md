# GWDelta

<div class="gwdelta-masthead">
  <img src="assets/gwdelta-mark.png" alt="GWDelta logo" width="300">
</div>

GWDelta is a toolkit for fast single-detector and detector-network response calculations for space-based gravitational-wave detectors, focusing on LISA-like triangular constellations.

The response code can run on CPU or through `force_backend="cuda12x"` with the modified [FastLISAResponse](https://github.com/mikekatz04/lisa-on-gpu) fork [`cao-yan-phys/lisa-on-gpu`](https://github.com/cao-yan-phys/lisa-on-gpu) and [`lisatools`](https://github.com/mikekatz04/LISAanalysistools). Instrumental noise generated with [Triangle-Simulator](https://github.com/TriangleDataCenter/Triangle-Simulator) can be processed with the GPU-accelerated recursive TDI module.

Besides plane gravitational waves, GWDelta can also calculate TDI signals from general linear metric perturbations in the fixed-background-trajectory nonrelativistic test-mass approximation.

`gwdelta.precise_tdi.compute_tdi2_ae()` computes only the second-generation $A,E$ channels. It is slower than the FastLISAResponse GPU routine, but evaluates the nested TDI delays independently, avoiding an interpolation residual that can be comparable to exceptionally weak signals. `pytdi_response.compute_tdi2()` provides an optional [PyTDI](https://lisa.pages.in2p3.fr/LDPG/wg6_inrep/pytdi/) backend for second-generation Michelson channels.

The adopted Fourier convention is $\widetilde X(f)=\int X(t)e^{2\pi ift}dt$. Below we use $c=\hbar=G=1$.

## Examples

### SMBHB merger

The example below compares three Taiji response calculations for a precessing quasi-circular SMBHB waveform generated with `SEOBNRv5PHM` (including null displacement memory from all $l=2$ modes computed perturbatively):

- second-generation $A,E$ channels with a realistic Taiji orbit;
- second-generation $A,E$ channels with a simple orbit in the static equal-arm approximation (SEA);
- an analytic static equal-arm frequency-domain response.

![Taiji TDI response comparison](figures/taiji_static_tdi2_memory_demo.png)

<p align="center">
<img src="figures/taiji_ae_time_frequency.png" alt="Taiji A/E time-frequency map" width="600">
</p>

### Stellar-mass BBH merger

The example below compares four LISA TDI2 response calculations for nonprecessing quasi-circular stellar-mass BBH $(2,0)$- and $(3,0)$-mode waveforms generated with `NRHybSur3dq8_CCE`.

The analytic responses are calculated using (I) FFT $[\dot h_{l,0}]/(-2\pi i f)$, (II) $\tilde h_\infty (f)$ constructed using an effective 0PN extrapolation, (III) FFT of Tukey-windowed $h_{l,0}(t)$.

<p align="center">
<img src="figures/lisa_stellar_bbh_cce_h20_tdi2.png" width="49%">
<img src="figures/lisa_stellar_bbh_cce_h30_tdi2.png" width="49%">
</p>

### Slow inspiral

The example below compares two LISA TDI2 response calculations for a one-year nonspinning eccentric comparable-mass compact-binary waveform generated with an analytic kludge (AK) model. A PN waveform aligned to the same initial conditions is included as a diagnostic reference.

Binary (redshifted) masses: $m_1=50M_\odot$ , $m_2=30M_\odot$ ; symmetric mass ratio: $\nu=0.234375$ ; luminosity distance: $100\mathrm{Mpc}$ ; eccentricity: $e_t=0.1$ ; frequency markers: f22_start $=5.000\mathrm{mHz}$ , f22_end $\simeq 5.025\mathrm{mHz}$.

The parameters of the AK and PN models are matched initially. The PN model uses the 1PN QK parametrization and 3PN evolution equations for $x(t)$ and $e_t(t)$. The waveform amplitude includes only the Newtonian quadrupolar $h_{2,0}$ and $h_{2,\pm2}$ modes. In the AK model, the harmonic phase includes a cubic-in-time term, and the periastron-precession phase includes a quadratic-in-time term.

Run `python examples/lisa_ak_tdi2_1yr_demo.py --waveform-npz waveform.npz` with an external NPZ containing `t_seconds` (uniform SSB time in seconds starting at zero), `h_plus`, and `h_cross` (dimensionless strain); optional arrays `pn_h_plus` and `pn_h_cross` use the same grid, and optional scalars `f22_start_hz` and `f22_end_hz` mark the spectrum.

![One-year AK LISA response comparison](figures/lisa_ak_tdi2_1yr_demo.png)

![One-year AK LISA A-channel zoom](figures/lisa_ak_tdi2_1yr_demo_A_zoom.png)

### Observation in a network

The script below computes the $A,E$-channel SNR of a monochromatic elliptically polarized source with time-domain TDI2 responses and the built-in instrumental-noise PSDs:

```bash
python examples/monochromatic_snr_time_domain.py --years 1 --frequency 0.003 --amplitude 1e-22 --detectors all --response-backend cuda12x
```

`--detectors all` uses the built-in analytic orbit models for LISA, Taiji, TianQin, and BBO. The script prints one SNR per detector and writes a JSON summary under `outputs/monochromatic_snr_time_domain/`.

The source model is $h_+(t)=h_0\cos(2\pi f_0 t+\phi_0)$ and $h_\times(t)=\epsilon h_0\cos(2\pi f_0 t+\phi_0+\delta_\times)$. Here `--ellipticity` is $\epsilon$, `--phase` is $\phi_0$, and `--cross-phase` is the relative phase $\delta_\times$ of $h_\times$ with respect to $h_+$. The default `--cross-phase -1.57079632679` gives the usual quadrature phase.

Common source and response options are:

```bash
python examples/monochromatic_snr_time_domain.py \
  --years 1 \
  --dt 30 \
  --f0 0.003 \
  --amplitude 1e-22 \
  --ellipticity 1.0 \
  --phase 0.0 \
  --cross-phase -1.57079632679 \
  --lam 0.3 \
  --beta 0.4 \
  --detectors lisa,taiji \
  --tdi-generation second \
  --response-backend cuda12x
```

The optional parameters are `--years`, `--dt`, `--frequency`/`--f0`, `--amplitude`, `--ellipticity`, `--phase`, `--cross-phase`, `--lam`, `--beta`, `--detectors`, `--tdi-generation`, `--response-backend`, `--order`, `--t-buffer`, `--trim-garbage`/`--no-trim-garbage`, `--orbit-dt`, `--orbit-margin-s`, `--orbit-config-json`, `--skip-unavailable`, `--output-json`, and `--no-output-json`.

For this script, each selected detector starts from the default initial configuration of its built-in orbit model at local `t=0`; the orbit then evolves for the requested observation time. The initial configuration can be changed with `--orbit-config-json`. The JSON object is keyed by detector name and uses the same parameter names as `OrbitSpec`, including degree aliases such as `center_phase_deg`, `cartwheel_phase_deg`, `plane_inclination_deg`, `normal_lon_deg`, and `normal_lat_deg`:

```json
{
  "lisa": {"center_phase_deg": -10.0, "cartwheel_phase_deg": 80.0},
  "taiji": {"center_phase_deg": 30.0, "cartwheel_phase_deg": -70.0},
  "tianqin": {"center_phase_deg": 5.0, "normal_lon_deg": 120.5, "normal_lat_deg": -4.7},
  "bbo": {"center_phase_deg": -30.0}
}
```

```bash
python examples/monochromatic_snr_time_domain.py --detectors all --orbit-config-json orbit_config.json
```

For direct network-response calculations from SSB-frame polarizations:

```python
from gwdelta import DetectorNetwork

net = DetectorNetwork("lisa,taiji,tianqin,bbo", force_backend="cuda12x")
response = net.compute_response(
    t,
    h_plus,
    h_cross,
    lam=0.3,
    beta=0.4,
    tdi_generation="second",
    tdi_chan="AE",
)

A_lisa = response["lisa"].channels["A"]
E_lisa = response["lisa"].channels["E"]
```

### Solar oscillation

The example below computes the second-generation $A,E$ signals and one-year SNRs produced by an oscillating component of the Sun's mass quadrupole moment with a realistic LISA orbit.

We consider the solar $(l,m,n)=(2,2,-1)$ $g$ mode. The updated MESA GS98 model gives $f_Q=0.293\,\mathrm{mHz}$, $J_2=5.38\times10^{-3}$, and $V_2=1.96\times10^5\,\mathrm{m\,s^{-1}}$, with $J_2$ and $V_2$ normalized to unit dimensionless radial surface displacement ([arXiv:2602.18385](https://arxiv.org/abs/2602.18385)). The model is nonrotating and retains a single $m=2$ component; rotational splitting and the associated pattern rotation are omitted. Solar $g$ modes remain unconfirmed; this example assumes a disk-integrated line-of-sight velocity amplitude of $0.1\,\mathrm{mm\,s^{-1}}$ to normalize the quadrupole moment ([arXiv:0904.1943](https://arxiv.org/abs/0904.1943)). The solar spin axis follows the [NASA SOHO convention](https://sohoftp.nascom.nasa.gov/sdb/soho/ancillary/). The calculation includes both photon propagation and the leading nonrelativistic test-mass motion, using the monochromatic forced solution.

For a one-year observation, the LISA TDI2 instrumental-noise PSD in the SEA gives the SNRs $\rho_A\approx0.0104$, $\rho_E\approx0.0104$, and $\rho_{AE}\equiv(\rho_A^2+\rho_E^2)^{1/2}\approx0.0147$.

![Solar-quadrupole response with a realistic LISA orbit](figures/lisa_solar_quadrupole_snr_demo.png)

### Constant-velocity point mass

The example below computes the second-generation $A,E$ signals of a constant-velocity point mass with a realistic LISA orbit, separating the photon-propagation and endpoint-velocity contributions [warning: the perturbed orbit is not fully taken into account].

The point mass has rest mass $M\approx5.03\times10^{-11}M_\odot$. At the reference time $t_{\mathrm{ref}}$, its velocity relative to the constellation center is half the speed of light in the $+z$ direction of the SSB frame, and its separation perpendicular to this velocity is $b=5\times10^{12}\,\mathrm{m}$. The endpoint-velocity term is obtained by integrating the leading nonrelativistic test-mass acceleration along the prescribed LISA trajectories, with $\delta\mathbf V$ initialized to zero at the start of the integration grid.

To avoid an interpolation residual larger than the required accuracy for this exceptionally weak signal, the $A,E$ channels are evaluated with `gwdelta.precise_tdi.compute_tdi2_ae()` rather than `FastLISAResponseTDI.compute_links()`.

![Constant-velocity point-mass response with a realistic LISA orbit](figures/lisa_constant_velocity_point_mass_demo.png)

### Soft-signal templates

`soft_template.spectrum()` returns the frequency-domain waveform template for soft signals of displacement, velocity, and integrated-displacement memory (see [arXiv:2603.28689](https://arxiv.org/abs/2603.28689)). The following figure (`taiji_soft_template_snr.py`) compares $d\rho_{A+E}^2/d\ln f$ from the first-generation $A,E$ channels in the SEA, with each curve normalized to its peak, for normal incidence of the GW burst on Taiji. The squared optimal SNR is proportional to the area under each curve.

<p align="center">
<img src="figures/taiji_soft_template_snr.png" alt="Taiji SNR-squared density for three soft-memory templates" style="zoom: 33%;" />
</p>

### Soft-signal injection

This example injects a soft displacement-memory signal into the [TDCII2.3 training set](https://zenodo.org/records/17538642/files/TDCII2.3.h5) (see [`Taiji-Data-Challenge-II-Docs-Links`](https://github.com/TriangleDataCenter/Taiji-Data-Challenge-II-Docs-Links)), which contains instrumental noise and MBHB signals but no Galactic binary signals. The second-generation $A,E$ signals (top panel) are computed with the numerical Taiji orbit and downsampled to the background cadence of 5 s. The signal is scaled to an optimal SNR of 8. The gray curves in the top panel show the background. The bottom panel shows the matched-filter SNR before and after injection, with sky position and polarization fixed. The horizontal axis shows trial SSB arrival times $\tau$ relative to the injected arrival time $t_*$ (dotted line).

<p align="center">
<img src="figures/taiji_tdc_soft_injection.png" width="650">
</p>

### Squeezed GW

Gravitational waves need not be in coherent states, and their quantum state (in principle) can affect the statistics of the interferometric response. The figure below shows the phase variances and symmetrized cross-covariance of the second-generation $A,E$ signals due to a plane GW with frequency $f=20\,\text{mHz}$ in a squeezed vacuum state (with a squeezing parameter of $r=0.5$), normalized by the sum of the two single-mode vacuum variances, for a static unequal-arm LISA constellation.

<p align="center">
<img src="figures/lisa_squeezed_tdi.png" width="650">
</p>

## General Metric-Perturbation Response

GWDelta evaluates the leading one-way fractional-frequency response of prescribed spacecraft trajectories to a general linear metric perturbation. In SSB coordinates $(t,\mathbf x)$, write

$$
ds^2=-(1+2\Psi)dt^2+2\Xi_i\,dt\,dx^i
+(\delta_{ij}+H_{ij})dx^i dx^j.
$$

To linear order in the metric perturbation $h_{ab}=g_{ab}-\eta_{ab}$, $R_{abcd}\approx\frac{1}{2}\left(
\partial_c \partial_b h_{da}
-
\partial_d \partial_b h_{ca}
+
\partial_d \partial_a h_{bc}
-
\partial_c \partial_a h_{bd}
\right)$, and $R_{0i0j}\approx-\frac{1}{2}\ddot H_{ij}+\partial_i\partial_j\Psi+\frac{1}{2}(\dot\Xi_{i,j}+\dot\Xi_{j,i})$. Possible gauge choices include the Poisson gauge ($H_{ij}=-2\Phi\delta_{ij}+h_{ij}^\text{TT}$, $\partial_i \Xi_i=\partial_i h_{ij}^\text{TT}=\delta_{ij}h_{ij}^\text{TT}=0$), synchronous gauge ($h_{0a}=0$), harmonic gauge ($\partial^ah_{ab}-\frac{1}{2}\partial_b{h^a}_a=0$), and any other gauge related by a linearized diffeomorphism ($h_{ab}\mapsto h_{ab}+\partial_a \xi_b+\partial_b\xi_a$, for which $x^a\mapsto x^a-\xi^a$). Here we do not need to make a special choice.

For a link emitted by spacecraft $j$ at $(t_{\mathrm{e}},\mathbf x_{\mathrm{e}})$ and received by spacecraft $i$ at $(t_{\mathrm{r}},\mathbf x_{\mathrm{r}})$, define

$$
L=|\mathbf x_{\mathrm{r}}-\mathbf x_{\mathrm{e}}|,\qquad
\hat{\mathbf{k}}=\frac{\mathbf x_{\mathrm{r}}-\mathbf x_{\mathrm{e}}}{L},\qquad
\mathcal P=\Psi-\hat{\mathbf{k}}_a\Xi_a-\frac12 \hat{\mathbf{k}}_a \hat{\mathbf{k}}_bH_{ab}.
$$

Along the unperturbed photon trajectory

$$
\mathbf x_\gamma(t)=\mathbf x_{\mathrm{e}}
+\frac{t-t_{\mathrm{e}}}{t_{\mathrm{r}}-t_{\mathrm{e}}}
(\mathbf x_{\mathrm{r}}-\mathbf x_{\mathrm{e}}),
$$

the one-way fractional-frequency shift is

$$
y_{i\leftarrow j}=\Psi_{\mathrm{e}}-\Psi_{\mathrm{r}}
+\int_{t_{\mathrm{e}}}^{t_{\mathrm{r}}}
\partial_t\mathcal P[t,\mathbf x_\gamma(t);\hat{\mathbf{k}}]\,dt
-\hat{\mathbf{k}}\cdot
(\delta\mathbf V_{\mathrm{r}}-\delta\mathbf V_{\mathrm{e}}).
$$

Here $\Psi_{\mathrm{e}}=\Psi(t_{\mathrm{e}},\mathbf x_{\mathrm{e}})$ and $\Psi_{\mathrm{r}}=\Psi(t_{\mathrm{r}},\mathbf x_{\mathrm{r}})$, while $\delta\mathbf V_{\mathrm{e}}$ and $\delta\mathbf V_{\mathrm{r}}$ are the metric-induced velocity perturbations of the emitter and receiver. GWDelta evaluates the direct response from the metric components $\Psi$, $\Xi_i$, and $H_{ij}$ and their time derivatives supplied by the model. The link order is `12,23,31,13,32,21`.

For the optional endpoint term, the velocity perturbation along a prescribed background trajectory $\mathbf x_A^{(0)}(t)$ obeys

$$
\delta a_A^i(t)
=-\partial_i\Psi\bigl[t,\mathbf x_A^{(0)}(t)\bigr]
-\partial_t\Xi_i\bigl[t,\mathbf x_A^{(0)}(t)\bigr],
\qquad
\frac{d\,\delta V_A^i}{dt}=\delta a_A^i .
$$

(Velocity-dependent and displacement-dependent terms in the acceleration are omitted.) The resulting $\delta\mathbf V_A$ enters the endpoint Doppler term.

The following metric models are built in:

### `RetardedQuadrupoleMode`

For a source at $\mathbf x_{\mathrm{s}}$, define $\mathbf R=\mathbf x-\mathbf x_{\mathrm{s}}$, $R=|\mathbf R|$, $\mathbf n=\mathbf R/R$, and $u=t-R$. The real STF quadrupole is $I_{ab}(u)=\mathrm{Re}\!\left(\mathcal I_{ab}e^{-i\omega_Q u}\right)$, where $\mathcal I_{ab}$ is its complex STF amplitude, $\omega_Q=2\pi f_Q$, and dots denote derivatives with respect to $u$. The model is

$$
\begin{aligned}
h_{00}&=n_an_b
\left(\frac{3I_{ab}}{R^3}+\frac{3\dot I_{ab}}{R^2}
+\frac{\ddot I_{ab}}{R}\right),\\
\Psi&=-\frac12h_{00},\\
\Xi_a&=-2n_b
\left(\frac{\dot I_{ab}}{R^2}+\frac{\ddot I_{ab}}{R}\right),\\
H_{ab}&=h_{00}\delta_{ab}+\frac{2}{R}\ddot I_{ab}.
\end{aligned}
$$

The $R^{-3}$, $R^{-2}$, and $R^{-1}$ contributions are, respectively, the near-, intermediate-, and radiation-zone parts of the first-post-Minkowskian quadrupole metric ([arXiv:gr-qc/0603064](https://arxiv.org/abs/gr-qc/0603064)).

`steady_state_test_mass_motion()` evaluates the nonrelativistic test-mass motion driven by $I_{ab}(u)$ using the steady-state forced solution.

### `SmoothVaidyaMassLoss`

Following [Vaidya (1951)](https://doi.org/10.1007/BF03173260) and [Lindquist, Schwartz, and Misner (1965)](https://doi.org/10.1103/PhysRev.137.B1364), the exact outgoing Vaidya line element for spherically symmetric null radiation is

$$
ds^2=-\left[1-\frac{2M(u)}{R}\right]du^2-2\,du\,dR+R^2(d\theta^2+\sin^2\theta\,d\phi^2).
$$

Here $\mathbf R=\mathbf x-\mathbf x_{\mathrm{s}}$, $R=|\mathbf R|$, $\mathbf n=\mathbf R/R$, $u=t-R$, and $M(u)=M_{\mathrm i}-\Delta M F(u)$, with $\Delta M>0$. The mass-loss profile $F(u)$ is nondecreasing, with $F(-\infty)=0$ and $F(+\infty)=1$. With $t=u+R$, in the weak-field regime,

$$
\Psi=-\frac{M(u)}{R},\qquad
\Xi_a=-\frac{2M(u)}{R}n_a,\qquad
H_{ab}=\frac{2M(u)}{R}n_an_b.
$$

`SmoothVaidyaMassLoss` omits the initial mass $M_{\mathrm i}$ in $M(u)=M_{\mathrm i}-\Delta M F(u)$, and uses the smooth profile:

$$
F(u)=\frac{1+\tanh[(u-u_0)/\tau]}{2},
$$

where $u_0$ and $\tau>0$ set the transition time and width.

To improve numerical stability, the one-way frequency shift is calculated in synchronous gauge, including photon propagation and endpoint motion (the result in the SEA has been checked against the calculation in the gauge used above). The calculation runs on CPU. Automatic endpoint integration requires pre-loss orbit coverage; otherwise, initial conditions should be supplied through `integrate_test_mass_motion()`. The optional `background_acceleration_jacobian(t, x, v)` accounts for the leading-order effects due to the change in background acceleration $\mathbf{a}_{\mathrm{bg}}$ caused by the endpoint displacement. It takes the SSB time $[\text{s}]$ and the 3D background position $\text{[m]}$ and velocity $[\text{m}\,\text{s}^{-1}]$ and returns the $3\times3$ matrix $\partial a_{\mathrm{bg}}^i/\partial x^j$ $[\mathrm{s}^{-2}]$.


### `ConstantVelocityPointMass`

For a particle of rest mass $M$, let $\mathbf z_{\mathrm{ref}}$ be its position at $t_{\mathrm{ref}}$ and $\mathbf v$ its (constant) velocity in the SSB frame:

$$
\mathbf z(t)=\mathbf z_{\mathrm{ref}}+\mathbf v(t-t_{\mathrm{ref}}),\qquad
\mathbf R=\mathbf x-\mathbf z(t),\qquad R=|\mathbf R|.
$$

Define $\boldsymbol\beta=\mathbf v$, $\beta^2=\boldsymbol\beta\cdot\boldsymbol\beta$, and $\gamma=(1-\beta^2)^{-1/2}$, with

$$
\rho^2=R^2+\gamma^2(\boldsymbol\beta\cdot\mathbf R)^2,\qquad
\phi=\frac{M}{\rho}.
$$

At first post-Minkowskian order in harmonic coordinates,

$$
\Psi=-(2\gamma^2-1)\phi,\qquad
\Xi_a=-4\gamma^2\beta_a\phi,\qquad
H_{ab}=2\phi(\delta_{ab}+2\gamma^2\beta_a\beta_b).
$$

Following [Kopeikin and Schäfer (1999)](https://arxiv.org/abs/gr-qc/9902030), the photon-propagation term is evaluated analytically and is exact in $\beta$.

## Dark Radiation Field Signals

The worldline action of a point particle with mass $m_\text{p}$, scalar charge $q_\phi$, and vector charge $q_A$ is given by

$$
S=\int (-m_\text{p}+q_\phi\phi)\,d\tau+ \int q_A A_a dX^a, \label{coupling}
$$

where $\tau$ denotes the proper time. The acceleration of such a point particle induced by weak scalar and vector waves, in the nonrelativistic approximation, is

$$
\delta\dot{\mathbf V}
=\frac{q_\phi}{m_{\mathrm p}}\nabla\phi
-\frac{q_A}{m_{\mathrm p}}\left(\nabla A^0+\partial_t\mathbf A\right),
$$

where $A^\mu=(A^0,\mathbf A)$, and we neglect terms dependent on the test mass velocity.

`bosonic_field_response` computes the response to a scalar or vector plane wave. The input spectra are $\widetilde X(f)$, where $X=(q_\phi/m_{\mathrm p})\phi$ or $(q_A/m_{\mathrm p})\mathbf A$, with $A^0$ determined by the Lorenz condition. The fields in the time domain are given by

$$
\begin{aligned}
X(t,\mathbf x)&=2\,\mathrm{Re}\int_{f_m}^{\infty}
\widetilde X(f)e^{-2\pi if[t-v_g(f)\hat{\mathbf n}\cdot\mathbf x]}df,\\
v_g(f)&=\sqrt{1-(f_m/f)^2}.
\end{aligned}
$$

Here $\hat{\mathbf n}$ is the propagation direction and $f_m=\frac{m}{2\pi}$ is the Compton frequency of the scalar or vector field with mass $m$. The leading one-way frequency shift due to the endpoint velocity perturbations is

$$
y_{i\leftarrow j}(t)=-\hat{\mathbf k}\cdot
\left[\delta\mathbf V_i(t)-\delta\mathbf V_j(t-L_{ij})\right].
$$

Here $\hat{\mathbf k}$ points from emitter $j$ to receiver $i$, and $L_{ij}$ is the light-travel time.

## Plane-GW Polarizations

For a null plane wave in synchronous gauge, $h_{ij}=\sum_A h_A e^A_{ij}$. With a right-handed orthonormal triad $(\hat{\mathbf k},\mathbf a,\mathbf b)$, where $\hat{\mathbf k}$ is the propagation direction, the six polarization tensors in the $E(2)$ classification of [Eardley et al. (1973)](https://doi.org/10.1103/PhysRevLett.30.884) are

$$
\begin{aligned}
e^{+} &= \mathbf a\otimes\mathbf a-\mathbf b\otimes\mathbf b,
& e^{\times} &= \mathbf a\otimes\mathbf b+\mathbf b\otimes\mathbf a, \\
e^{x} &= \mathbf a\otimes\hat{\mathbf k}+\hat{\mathbf k}\otimes\mathbf a,
& e^{y} &= \mathbf b\otimes\hat{\mathbf k}+\hat{\mathbf k}\otimes\mathbf b, \\
e^{b} &= \mathbf a\otimes\mathbf a+\mathbf b\otimes\mathbf b,
& e^{l} &= \sqrt{2}\hat{\mathbf k}\otimes\hat{\mathbf k}.
\end{aligned}
$$

They satisfy $e^A_{ij} e^B_{ij}=2\delta^{AB}$. `sky_basis(lam, beta)` and `polarization_tensors(lam, beta)` return the triad and tensors, respectively; `lam` and `beta` are the ecliptic longitude and latitude of the source direction $-\hat{\mathbf k}$ in the SSB frame. In the static equal-arm approximation, `link_fd_polarization_response()` returns the frequency-domain link responses $R^A_{ij}(f)$ for all six polarizations. `StaticTaijiFDResponse.xyz_polarizations()`, `.aet_polarizations()`, and `.ae_polarizations()` compute the TDI response from one or more polarization spectra keyed by `plus`, `cross`, `vector_x`, `vector_y`, `breathing`, and `longitudinal`. For a prescribed orbit, `FastLISAResponseTDI.compute_polarizations()` computes the TDI response from time-domain strains with the same keys, constructing the polarization tensors internally. The `source_time_s` grid must cover all retarded SSB times evaluated along the links.

## Orbit Models and Data Sources

GWDelta can build FastLISAResponse-compatible orbit objects from the following `base` options:

| `base`            | Detector/orbit        | Source                                                       |
| ----------------- | --------------------- | ------------------------------------------------------------ |
| `lisa-simple`     | LISA simple equal-arm orbit | Built-in rigid heliocentric cartwheel model             |
| `taiji-simple`    | Taiji simple equal-arm orbit | Built-in rigid heliocentric cartwheel model             |
| `taiji-accurate`  | Taiji numerical orbit | `MicroSateOrbit.hdf5` from [`TriangleDataCenter/Triangle-Simulator/OrbitData/MicroSateOrbitEclipticTCB`](https://github.com/TriangleDataCenter/Triangle-Simulator/tree/main/OrbitData/MicroSateOrbitEclipticTCB) (covers 114 days) |
| `esa`             | LISA numerical orbit  | `ESAOrbits` from [`LISAanalysistools`](https://github.com/mikekatz04/LISAanalysistools) |
| `bbo-stage1-simple` | BBO Stage 1 orbit   | Built-in rigid heliocentric cartwheel model                  |
| `tianqin-simple`  | TianQin orbit         | Built-in rigid geocentric cartwheel model                     |
| `file`            | User orbit            | Sampled NPZ/CSV orbit data                                   |

**Warning:** The realistic LISA and Taiji orbit data files use the reverse `1,2,3` spacecraft ordering from the analytic response formulas in this code; GWDelta relabels spacecraft `1` and `2` and the corresponding light-time links internally when building the analytic-comparison orbit.

GWDelta can also generate simple equal-arm orbits from the three spacecraft positions of a supplied orbit at `reference_time_s`. For the realistic LISA and Taiji orbit files, first apply `make_standard_convention_orbits()` before extracting those positions.

The static helper builds a fixed equal-arm triangle with the same reference center, sets the effective arm length to the median reference arm length, and fits the analytic triangle orientation:

```python
from gwdelta import make_static_equal_arm_orbits_from_reference

simple_orbits, match = make_static_equal_arm_orbits_from_reference(
    reference_positions_m,
    duration_s=duration_s,
    reference_time_s=reference_time_s,
    center_at_reference=True,
    force_backend="cuda12x",
)
```

The dynamic helper matches the center, arm length, and analytic triangle orientation at `reference_time_s`, then lets the simple equal-arm orbit evolve with a guiding-center period of one sidereal year:

```python
from gwdelta import make_dynamic_equal_arm_orbits_from_reference

simple_orbits, match = make_dynamic_equal_arm_orbits_from_reference(
    reference_positions_m,
    duration_s=duration_s,
    reference_time_s=reference_time_s,
    orbit_dt=600.0,
    force_backend="cuda12x",
)
```

The returned `match` records the fitted geometry and fit residual.

`analytic_orbits.detector_to_ssb()` converts the detector-frame (defined by the matched equal-arm constellation in the convention of [arXiv:2603.28689](https://arxiv.org/abs/2603.28689)) sky and polarization angles and the arrival time at the constellation center to `(lam, beta, psi_ssb, t_ssb)`. It takes the SC positions in the SSB frame at the chosen epoch in spacecraft order `1,2,3`.

Orbit parameters can be changed through `make_orbits_from_spec`:

```python
from gwdelta import make_orbits_from_spec

orbits = make_orbits_from_spec(
    {
        "base": "taiji-accurate",
        "orbit_dir": "path/to/MicroSateOrbitEclipticTCB",
        "orbit_dt": 600.0,
        "time_offset": 0.0,
        "center_phase_deg": 20.0,
        "rotate_z_deg": 0.0,
        "translation_m": [0.0, 0.0, 0.0],
        "scale": 1.0,
    },
    duration=86400.0,
    force_backend="cpu",
)
```

Set `base` explicitly. The default values for the other optional orbit parameters are:

- `orbit_dt=600 s`;
- `time_offset=0`;
- `rotate_z_deg=0`;
- `translation_m=[0,0,0]`;
- `scale=1`;
- `armlength_m=None`, meaning use the source orbit value;
- `links=[12,23,31,13,32,21]`;
- `use_project_phase_defaults=True`.

Project phase defaults align LISA simple orbits to a center phase of `-20 deg` at local `t=0`, and Taiji simple/realistic orbits to `+20 deg`. Set `use_project_phase_defaults=False` to disable the default phase alignment.

Family-specific defaults:

- `lisa-simple`: `armlength_m=2.5e9`, guiding-center radius `1 AU`, center phase `-20 deg`, cartwheel period one sidereal year, cartwheel phase `90 deg`, detector-plane normal inclination `60 deg`.
- `taiji-simple`: `armlength_m=3.0e9`, guiding-center radius `1 AU`, center phase `+20 deg`, cartwheel period one sidereal year, cartwheel phase `-90 deg`, detector-plane normal inclination `60 deg`.
- `bbo-stage1-simple`: `armlength_m=5.0e7`, guiding-center radius `1 AU`, center phase `-20 deg`, cartwheel period one sidereal year, cartwheel phase `90 deg`, detector-plane normal inclination `60 deg` (see [arXiv:gr-qc/0506015](https://arxiv.org/abs/gr-qc/0506015)).
- `tianqin-simple`: geocentric radius `1.0e8 m`, arm length `sqrt(3) * 1.0e8 m`, guiding-center radius `1 AU`, fixed plane normal at longitude `120.5 deg` and latitude `-4.7 deg` (see [arXiv:2012.03260](https://arxiv.org/abs/2012.03260)).

<iframe class="constellation-orbit-view" src="interactive/constellation_orbits.html" title="Built-in constellation trajectories and initial configurations"></iframe>

## TDI Options

`tdi` selects the TDI combination; `tdi_chan` selects the output channels:

- `tdi="1st generation"`: first-generation Michelson channels (see [arXiv:gr-qc/0409034](https://arxiv.org/abs/gr-qc/0409034)).
- `tdi="2nd generation"`: second-generation Michelson channels (see [arXiv:gr-qc/0310017](https://arxiv.org/abs/gr-qc/0310017)).
- `tdi="hybrid relay"`: second-generation hybrid Relay channels (see [arXiv:2403.01490](https://arxiv.org/abs/2403.01490)).
- `tdi=[...]`: a custom TDI combination, with each term specifying `link`, `links_for_delay`, and `sign`.
- `tdi_chan="XYZ"`: return the Michelson channels `X,Y,Z`.
- `tdi_chan="UVW"`: return the hybrid Relay channels `U,V,W`.
- `tdi_chan="AET"`: return the corresponding `A,E,T` channels (see [arXiv:gr-qc/0209039](https://arxiv.org/abs/gr-qc/0209039)).
- `tdi_chan="AE"`: return the corresponding `A,E` channels.

For a given source direction, `null_response.xyz_null_response()` constructs a linear combination of second-generation $X,Y,Z$ channels that cancels both tensor polarizations for the frozen constellation geometry at a specified time.

Examples:

```python
from gwdelta import FastLISAResponseTDI

michelson = FastLISAResponseTDI(
    orbits=orbits,
    tdi="2nd generation",
    tdi_chan="AE",
)

hybrid_relay = FastLISAResponseTDI(
    orbits=orbits,
    tdi="hybrid relay",
    tdi_chan="AET",
)
```

For static equal-arm models, `gwdelta.noise` provides one-way instrumental-noise PSDs, TDI1/TDI2 A/E/T PSDs, and their diagonal inverse covariance. For static unequal arms, `gwdelta.tdi_noise` provides full TDI2 instrumental-noise CSDs ([arXiv:2111.00975](https://arxiv.org/abs/2111.00975)) in the `XYZ` or `AET` basis through `frozen_tdi2_noise_covariance()`.

![Frozen unequal-arm LISA TDI2 noise PSDs](figures/lisa_tdi2_unequal_arm_noise_psd.png)

![Frozen unequal-arm LISA TDI2 noise PSDs, linear ordinate](figures/lisa_tdi2_unequal_arm_noise_psd_linear.png)
