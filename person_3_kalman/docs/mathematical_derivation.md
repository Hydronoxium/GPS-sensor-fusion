# Constant-Velocity Kalman Filter: Mathematical Derivation

## 1. Scope and modelling assumptions

This document derives the two-dimensional constant-velocity Kalman filter used to fuse GPS position measurements with accelerometer-derived horizontal acceleration.

The model uses the following assumptions:

1. Motion is represented in a local, approximately Cartesian navigation frame whose coordinates are measured in metres.
2. The state contains horizontal position and velocity.
3. GPS provides noisy position observations.
4. The accelerometer provides a horizontal acceleration input after gravity compensation, rotation into the navigation frame, and bias correction.
5. The sampling interval between consecutive filter updates is $\Delta t$. If timestamps are irregular, the matrices must be recomputed using the actual interval at each step.
6. The nominal dynamics are constant velocity between updates, with measured acceleration entering as a control input.
7. Residual modelling error is represented by process noise, while GPS measurement error is represented by measurement noise.

The model is an approximation. In particular, phone accelerometer measurements require careful treatment of gravity, device orientation, sensor bias, and timestamp alignment.

## 2. State-space representation

For sample $k$, define the state vector

$$
\mathbf{x}_k =
\begin{bmatrix}
p_{x,k} \\
p_{y,k} \\
v_{x,k} \\
v_{y,k}
\end{bmatrix},
$$

where $(p_x, p_y)$ are horizontal position coordinates in metres and $(v_x, v_y)$ are horizontal velocity components in metres per second.

Let the horizontal acceleration input be

$$
\mathbf{u}_k =
\begin{bmatrix}
a_{x,k} \\
a_{y,k}
\end{bmatrix}.
$$

The linear state-space model is

$$
\mathbf{x}_{k+1} = \mathbf{F}_k \mathbf{x}_k + \mathbf{B}_k \mathbf{u}_k + \mathbf{w}_k,
$$

where $\mathbf{w}_k$ is zero-mean process noise with covariance

$$
\mathbb{E}[\mathbf{w}_k \mathbf{w}_k^T] = \mathbf{Q}_k.
$$

The GPS observation model is

$$
\mathbf{z}_k = \mathbf{H}\mathbf{x}_k + \mathbf{v}_k,
$$

where $\mathbf{v}_k$ is zero-mean measurement noise with covariance

$$
\mathbb{E}[\mathbf{v}_k \mathbf{v}_k^T] = \mathbf{R}_k.
$$

The standard Kalman assumptions additionally take process noise and measurement noise to be mutually uncorrelated and temporally white. Departures from these assumptions can affect filter consistency.

## 3. Derivation of the transition matrix ($F$)

Under constant velocity over an interval $\Delta t$,

$$
p_{x,k+1} = p_{x,k} + v_{x,k}\Delta t, \qquad p_{y,k+1} = p_{y,k} + v_{y,k}\Delta t,
$$

and

$$
v_{x,k+1} = v_{x,k}, \qquad v_{y,k+1} = v_{y,k}.
$$

Writing these four scalar equations in matrix form gives

$$
\mathbf{x}_{k+1} =
\underbrace{
\begin{bmatrix}
1 & 0 & \Delta t & 0 \\
0 & 1 & 0 & \Delta t \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1
\end{bmatrix}
}_{\mathbf{F}}
\mathbf{x}_k
$$

when acceleration and process noise are omitted. Therefore,

$$
\boxed{
\mathbf{F} =
\begin{bmatrix}
1 & 0 & \Delta t & 0 \\
0 & 1 & 0 & \Delta t \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1
\end{bmatrix}
}
$$

The matrix propagates the previous position and velocity to the next sample. Its entries are dimensionally consistent: the $\Delta t$ terms convert velocity into displacement.

## 4. Derivation of the control-input matrix ($B$)

For approximately constant acceleration during one interval,

$$
p_{x,k+1} = p_{x,k} + v_{x,k}\Delta t + \frac{1}{2}a_{x,k}\Delta t^2,
$$

$$
p_{y,k+1} = p_{y,k} + v_{y,k}\Delta t + \frac{1}{2}a_{y,k}\Delta t^2,
$$

$$
v_{x,k+1} = v_{x,k} + a_{x,k}\Delta t, \qquad v_{y,k+1} = v_{y,k} + a_{y,k}\Delta t.
$$

Separating the terms involving the state from those involving the acceleration input gives

$$
\mathbf{x}_{k+1} = \mathbf{F}\mathbf{x}_k +
\underbrace{
\begin{bmatrix}
\frac{1}{2}\Delta t^2 & 0 \\
0 & \frac{1}{2}\Delta t^2 \\
\Delta t & 0 \\
0 & \Delta t
\end{bmatrix}
}_{\mathbf{B}}
\begin{bmatrix}
a_{x,k} \\
a_{y,k}
\end{bmatrix}.
$$

Thus,

$$
\boxed{
\mathbf{B} =
\begin{bmatrix}
\frac{1}{2}\Delta t^2 & 0 \\
0 & \frac{1}{2}\Delta t^2 \\
\Delta t & 0 \\
0 & \Delta t
\end{bmatrix}
}
$$

This is a zero-order-hold approximation: the acceleration input is treated as constant over the interval. If the measured acceleration is noisy, its uncertainty must be represented consistently in the process-noise model; it should not be counted twice.

## 5. Derivation of the GPS observation matrix ($H$)

GPS provides position but does not directly provide the velocity state in this model. Let the GPS measurement be

$$
\mathbf{z}_k =
\begin{bmatrix}
z_{x,k} \\
z_{y,k}
\end{bmatrix}.
$$

Selecting the first two components of the state gives

$$
\mathbf{z}_k =
\underbrace{
\begin{bmatrix}
1 & 0 & 0 & 0 \\
0 & 1 & 0 & 0
\end{bmatrix}
}_{\mathbf{H}}
\mathbf{x}_k + \mathbf{v}_k.
$$

Therefore,

$$
\boxed{
\mathbf{H} =
\begin{bmatrix}
1 & 0 & 0 & 0 \\
0 & 1 & 0 & 0
\end{bmatrix}
}
$$

and the measurement residual is the difference between the observed GPS position and the position predicted by the model.

## 6. Process-noise covariance ($Q$)

The process-noise covariance describes uncertainty in the motion model that is not explained by the nominal state transition and control input. It can represent unmodelled acceleration, imperfect motion assumptions, and other residual dynamics.

One common model assumes continuous-time white acceleration disturbances with spectral density $q$, independently in the two horizontal axes. For one axis, integrating the acceleration disturbance into position and velocity over an interval $\Delta t$ gives the covariance block

$$
q
\begin{bmatrix}
\Delta t^3/3 & \Delta t^2/2 \\
\Delta t^2/2 & \Delta t
\end{bmatrix}.
$$

Arranging the two independent axes in the state order $[p_x, p_y, v_x, v_y]^T$ gives

$$
\boxed{
\mathbf{Q} = q
\begin{bmatrix}
\Delta t^3/3 & 0 & \Delta t^2/2 & 0 \\
0 & \Delta t^3/3 & 0 & \Delta t^2/2 \\
\Delta t^2/2 & 0 & \Delta t & 0 \\
0 & \Delta t^2/2 & 0 & \Delta t
\end{bmatrix}
}
$$

Here $q$ is the continuous-time acceleration-noise spectral density under this particular stochastic model. Its units and numerical value must be consistent with the coordinate and time units.

A different, also common, assumption is a random acceleration that is constant over each discrete interval. In that case, with

$$
\mathbf{G} =
\begin{bmatrix}
\frac{1}{2}\Delta t^2 & 0 \\
0 & \frac{1}{2}\Delta t^2 \\
\Delta t & 0 \\
0 & \Delta t
\end{bmatrix},
$$

one may use

$$
\mathbf{Q} = \mathbf{G}\boldsymbol{\Sigma}_a\mathbf{G}^T,
$$

where $\boldsymbol{\Sigma}_a$ is the covariance of the discrete acceleration disturbance. These two constructions correspond to different noise assumptions and should not be mixed. The implementation in `person_3_kalman/src/kalman_filter.py` uses this discrete piecewise-constant acceleration construction ($\boldsymbol{\Sigma}_a = \sigma_a^2 \mathbf{I}_2$).

When accelerometer readings are supplied as the control input, the process covariance should represent the remaining uncertainty in the dynamics. If the accelerometer input noise is modelled separately, its propagated contribution may be included through a covariance term such as $\mathbf{B}\boldsymbol{\Sigma}_u\mathbf{B}^T$. Avoid also adding the same uncertainty through another term in $\mathbf{Q}$, which would double-count it.

## 7. GPS measurement-noise covariance ($R$)

Suppose GPS position errors in the local $x$ and $y$ directions have variances $\sigma_x^2$ and $\sigma_y^2$, and are treated as uncorrelated. Then

$$
\boxed{
\mathbf{R} =
\begin{bmatrix}
\sigma_x^2 & 0 \\
0 & \sigma_y^2
\end{bmatrix}
}
$$

If the two coordinate errors are correlated, the off-diagonal terms should represent their covariance. The entries of $\mathbf{R}$ have units of square metres when position is measured in metres.

A larger $\mathbf{R}$ expresses less confidence in GPS measurements; a smaller $\mathbf{R}$ expresses more confidence. $\mathbf{R}$ should be estimated or justified from the dataset or a documented sensor-noise assumption rather than selected solely to make a plot look smoother.

## 8. Kalman prediction step

Let $\hat{\mathbf{x}}_{k|k}$ be the state estimate after processing sample $k$, and let $\mathbf{P}_{k|k}$ be its estimation-error covariance.

Before incorporating the next GPS observation, propagate the state through the motion model:

$$
\boxed{
\hat{\mathbf{x}}_{k+1|k} = \mathbf{F}\hat{\mathbf{x}}_{k|k} + \mathbf{B}\mathbf{u}_k
}
$$

The predicted covariance is obtained by propagating the previous estimation uncertainty through $\mathbf{F}$ and adding process uncertainty:

$$
\boxed{
\mathbf{P}_{k+1|k} = \mathbf{F}\mathbf{P}_{k|k}\mathbf{F}^T + \mathbf{Q}
}
$$

The predicted state is the estimate before the next GPS measurement is used. The predicted covariance quantifies uncertainty at this stage.

## 9. Kalman measurement-update step

When the next GPS observation $\mathbf{z}_{k+1}$ arrives, first calculate the innovation (measurement residual):

$$
\mathbf{y}_{k+1} = \mathbf{z}_{k+1} - \mathbf{H}\hat{\mathbf{x}}_{k+1|k}.
$$

Its covariance is

$$
\mathbf{S}_{k+1} = \mathbf{H}\mathbf{P}_{k+1|k}\mathbf{H}^T + \mathbf{R}.
$$

The Kalman gain is

$$
\boxed{
\mathbf{K}_{k+1} = \mathbf{P}_{k+1|k}\mathbf{H}^T \mathbf{S}_{k+1}^{-1}
}
$$

The gain determines how strongly the predicted state is corrected by the GPS innovation. The corrected state is

$$
\boxed{
\hat{\mathbf{x}}_{k+1|k+1} = \hat{\mathbf{x}}_{k+1|k} + \mathbf{K}_{k+1}\mathbf{y}_{k+1}
}
$$

A basic covariance update is

$$
\mathbf{P}_{k+1|k+1} = (\mathbf{I} - \mathbf{K}_{k+1}\mathbf{H})\mathbf{P}_{k+1|k}.
$$

For improved numerical robustness, the Joseph covariance form is

$$
\boxed{
\mathbf{P}_{k+1|k+1} =
(\mathbf{I} - \mathbf{K}_{k+1}\mathbf{H})
\mathbf{P}_{k+1|k}
(\mathbf{I} - \mathbf{K}_{k+1}\mathbf{H})^T +
\mathbf{K}_{k+1}\mathbf{R}\mathbf{K}_{k+1}^T
}
$$

The Joseph form is often preferable in a numerical implementation because it better preserves symmetry and positive semidefiniteness in finite-precision arithmetic.

In implementation, solve the linear system involving $\mathbf{S}$ rather than explicitly computing a matrix inverse when practical. For this small model either approach is computationally inexpensive, but a linear solve is generally more numerically robust.

## 10. Accelerometer gravity, frame, bias, and timing assumptions

### 10.1 Gravity compensation

An accelerometer measures specific force, not simply horizontal translational acceleration. Depending on the sensor convention, a stationary device can report a magnitude close to gravitational acceleration. The gravity contribution must therefore be removed using a clearly stated sign convention.

A generic navigation-frame relation is

$$
\mathbf{a}_{\text{nav}} = \mathbf{R}_{\text{nav}\leftarrow\text{body}}\mathbf{f}_{\text{body}} + \mathbf{g}_{\text{nav}},
$$

where:

- $\mathbf{f}_{\text{body}}$ is the measured specific-force vector in the device/body frame;
- $\mathbf{R}_{\text{nav}\leftarrow\text{body}}$ rotates vectors from the body frame into the navigation frame;
- $\mathbf{g}_{\text{nav}}$ is the gravity vector expressed in the navigation frame;
- $\mathbf{a}_{\text{nav}}$ is the resulting translational acceleration in the navigation frame.

The sign of the gravity term depends on the sensor's specific-force convention and coordinate-axis definition. It must be checked against the sensor documentation and a stationary-sensor test. The horizontal components of $\mathbf{a}_{\text{nav}}$ are used as $(a_x, a_y)$.

### 10.2 Coordinate-frame alignment

GPS positions and accelerometer-derived accelerations must refer to the same navigation frame. A phone's body axes rotate as the device is moved; body-frame accelerations cannot be inserted directly into a fixed east-north or local Cartesian state model unless the device orientation is accounted for.

The GPS latitude/longitude coordinates should first be mapped into a local metric coordinate system. The accelerometer vector must then be rotated into that same frame. The project should document the chosen axis directions and units.

### 10.3 Accelerometer bias

A simple measurement model is

$$
\mathbf{a}_{\text{meas}} = \mathbf{a}_{\text{true}} + \mathbf{b} + \boldsymbol{\eta},
$$

where $\mathbf{b}$ is accelerometer bias and $\boldsymbol{\eta}$ is measurement noise. If bias is estimated or calibrated, the corrected input is

$$
\mathbf{a}_{\text{corrected}} = \mathbf{a}_{\text{meas}} - \hat{\mathbf{b}}.
$$

This four-state filter does not explicitly estimate bias. Consequently, any remaining bias is an unmodelled acceleration error and can cause drift between GPS corrections. A more elaborate filter could augment the state with bias components, but that is outside the stated four-state model.

### 10.4 Timestamp alignment and sampling

GPS and accelerometer samples generally arrive at different rates. Each acceleration input must be associated with the interval over which it is applied, and GPS observations must be processed at their timestamps. Interpolation, aggregation, or resampling must be documented. For irregular sample intervals, use the actual $\Delta t_k$ to construct $\mathbf{F}_k$, $\mathbf{B}_k$, and $\mathbf{Q}_k$ for each step.

## 11. Quadratic position drift under uncompensated accelerometer bias

Consider one axis and suppose the true acceleration is $a(t)$, but the acceleration supplied to the filter contains a constant residual bias $b$:

$$
a_{\text{meas}}(t) = a(t) + b.
$$

The acceleration error is therefore

$$
e_a(t) = b.
$$

Since acceleration is the time derivative of velocity, integrating the constant acceleration error from an initial time $t = 0$ gives

$$
e_v(t) = \int_0^t b \, d\tau = bt,
$$

assuming zero initial velocity error. Position error is the integral of velocity error:

$$
e_p(t) = \int_0^t b\tau \, d\tau = \frac{1}{2}bt^2.
$$

Thus,

$$
\boxed{e_p(t) = \frac{1}{2}bt^2}
$$

for zero initial position and velocity errors. More generally, if the initial errors are $e_p(0)$ and $e_v(0)$,

$$
e_p(t) = e_p(0) + e_v(0)t + \frac{1}{2}bt^2.
$$

The quadratic term arises because a constant acceleration error is integrated once to produce a linearly growing velocity error and integrated a second time to produce a quadratically growing position error.

This derivation describes inertial propagation without corrective measurements. In a GPS-aided Kalman filter, each GPS update can reduce the accumulated position error. However, residual accelerometer bias can still distort the predicted trajectory and velocity between updates, and can degrade the fused estimate if the filter's uncertainty model does not account for the bias.

For two horizontal axes with constant bias vector $\mathbf{b}$, the corresponding position-error vector is

$$
\mathbf{e}_p(t) = \frac{1}{2}\mathbf{b}t^2
$$

under the same zero-initial-error assumption.

## 12. Computational complexity

Let $N$ be the number of time samples. The state dimension is fixed at four and the GPS observation dimension is fixed at two.

At each sample, the filter performs a fixed number of operations:

- state prediction using a $4 \times 4$ matrix and a four-element vector;
- covariance prediction using fixed-size matrix multiplications;
- innovation and innovation-covariance calculation using fixed-size matrices;
- Kalman-gain calculation, requiring a solve involving a $2 \times 2$ matrix;
- state and covariance correction using fixed-size matrix operations.

Because all matrix dimensions are constants independent of $N$, the work per sample is $O(1)$. Repeating the prediction and update for $N$ samples gives

$$
\boxed{T(N) = O(N)}.
$$

The filter needs only the current state estimate, covariance, current input, and current observation to proceed to the next sample. Therefore, its working memory is

$$
\boxed{M(N) = O(1)}
$$

when outputs are streamed or discarded after use. If all $N$ estimated positions or states are retained for plotting and evaluation, output storage requires $O(N)$ memory. The report should distinguish this output storage from the filter's constant-size working state.

This complexity result assumes fixed state and observation dimensions. If the state dimension were allowed to grow with the dataset size, the matrix-operation cost would no longer be constant per sample.

## 13. Interpretation of $Q$ and $R$

The relative scale of $\mathbf{Q}$ and $\mathbf{R}$ controls the balance between model prediction and GPS observations.

- Increasing $\mathbf{R}$ reduces trust in GPS measurements. The update generally applies a smaller correction and relies more heavily on the predicted motion.
- Decreasing $\mathbf{R}$ increases trust in GPS measurements. The estimate generally follows GPS more closely.
- Increasing $\mathbf{Q}$ represents greater uncertainty in the motion model. The predicted covariance grows more, which generally allows the GPS update to exert greater influence.
- Decreasing $\mathbf{Q}$ represents greater confidence in the assumed dynamics. The filter tends to preserve its predicted trajectory more strongly.

These are qualitative tendencies, not a substitute for parameter estimation or validation. The project should conduct controlled sensitivity experiments and report how the selected values were obtained.

## 14. Implementation consistency checklist

Before interpreting results, verify the following:

1. Position is represented in a local metric coordinate frame, not directly in latitude and longitude.
2. Position, velocity, acceleration, time, $\mathbf{Q}$, and $\mathbf{R}$ use consistent units.
3. The body-to-navigation rotation and gravity sign convention have been tested.
4. Accelerometer bias handling is stated; the four-state filter does not estimate bias unless the state is augmented.
5. GPS and accelerometer timestamps are aligned, and actual time intervals are used when sampling is irregular.
6. The chosen process-noise model is identified as either continuous white acceleration or discrete interval acceleration.
7. Accelerometer input uncertainty is not double-counted in $\mathbf{Q}$.
8. The covariance matrices are symmetric and positive semidefinite within numerical tolerance.
9. The implementation uses the same input sequence and evaluation interval as the comparison methods, except for the additional accelerometer input available to this fusion method.
10. Initialization of the state and covariance is documented and included in sensitivity testing.

## 15. Suggested viva questions

- Why does the state include velocity even though GPS measures position?
- What physical assumption leads to the $\Delta t$ terms in $\mathbf{F}$?
- Why does $\mathbf{B}$ contain both $\Delta t$ and $\Delta t^2/2$?
- What does each covariance matrix represent?
- How do the continuous-white-acceleration and discrete-acceleration constructions of $\mathbf{Q}$ differ?
- Why must phone accelerometer readings be gravity-compensated and rotated into the navigation frame?
- Why does a constant acceleration bias create quadratic position drift?
- Why is the filter's per-sample computational cost constant for a fixed four-state model?
- Why is working memory $O(1)$, while storing all outputs requires $O(N)$?
- What happens qualitatively when $\mathbf{Q}$ or $\mathbf{R}$ is made much larger or smaller?
