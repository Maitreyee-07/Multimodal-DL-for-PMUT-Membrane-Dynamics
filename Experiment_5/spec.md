# spec.md — Electrical → DHM Phase + Intensity Map Generation

## 1. Goal

Build a model that takes the electrical measurements used to drive the PMUT and predicts the corresponding DHM **phase maps** and **intensity maps** over one vibration cycle.

The core idea is:

```text
INPUT
Electrical data + frequency + voltage
        ↓
PREPROCESSING
Clean, align and normalize the data
        ↓
MODEL
Electrical encoder + conditional diffusion
        ↓
OUTPUT
Phase maps + intensity maps
```

The model uses diffusion because we want the network to learn how to generate a physically plausible DHM response from noise, rather than only learning a simple deterministic image regression.

The attached dataset describes a synchronized HF2LI–DHM experiment. HF2LI provides the PMUT drive and the DHM/stroboscopic system provides the phase reference. Dataset 1 varies voltage at five resonant modes; Dataset 2 varies frequency around the resonances. The DHM phase sequence represents one vibration cycle. 

---

# 2. What is one training example?

One acquisition condition is one training example.

For example:

```text
Mode: M2
Frequency: 1.00652 MHz
Voltage: 10 V
Electrical measurement: V(t), I(t), ...
DHM sequence:
    phase frame 0
    phase frame 1
    ...
    phase frame 63
```

The model learns:

```text
electrical condition
        ↓
DHM response for that condition
```

We must **not** randomly split individual frames between train and test because frames from the same vibration cycle are strongly related.

---

# 3. INPUT

The model should use all electrical information that is actually available.

## 3.1 Electrical waveform

Preferred:

```text
Voltage waveform V(t)
Current / electrical response I(t)
```

Other measured electrical channels can be included when available.

The actual electrical files should be inspected before implementation so that we use the real channel names and format.

## 3.2 Experimental parameters

Also provide:

```text
drive frequency
drive voltage
mode ID
frequency detuning from resonance
stroboscopic phase information
```

Only use parameters that actually exist in the dataset.

## 3.3 Optional reference optical data

For a stronger multimodal model, use a no-actuation/reference DHM intensity and phase map.

This is especially useful for intensity prediction because optical intensity contains static information about:

```text
membrane position
electrode structure
focus
illumination
surface appearance
```

The attached project description explains that phase is the main mechanical-response quantity, while intensity is mainly useful for optical/structural context.

Therefore the model should ideally predict the **dynamic change** while the reference image supplies the static structure.

---

# 4. PREPROCESSING

## Step 1 — Read the DHM `.bin` files

The supplied sample `.bin` files represent 800 × 800 maps stored as float32 payloads with a 23-byte header.

Conceptually:

```python
header = f.read(23)
data = np.frombuffer(f.read(), dtype="<f4")
map = data.reshape(800, 800)
```

The exact remaining header fields should be preserved unless confirmed from the DHM software documentation.

---

## Step 2 — Organize the vibration cycle

The DHM system samples different positions of the same periodic vibration.

For example:

```text
θ0
θ1
θ2
...
θ63
```

These are not independent images. Together they represent one vibration cycle.

Dataset 1 normally uses 64 samples/period. Dataset 2 mostly uses 64, but the M2 sweep uses only 8 samples/period and 5 repetitions.

Therefore the model should use the **actual phase positions recorded for each acquisition**, rather than assuming every acquisition has 64 frames.

---

## Step 3 — Average repetitions

If multiple repetitions are available:

```text
rep 1
rep 2
rep 3
       ↓
align by phase
       ↓
average / aggregate
```

For phase, use circular averaging because phase is periodic.

Keep the original repetitions as well because they tell us how noisy/repeatable the measurement is.

---

## Step 4 — Register the images

All frames belonging to one acquisition should be aligned to the same spatial coordinates.

Use the intensity/reference image to check:

```text
translation
rotation
scale
crop
```

Do not use strong elastic deformation because it could alter the real mode shape.

---

## Step 5 — Mask the PMUT

Create a membrane mask.

The model can still see the surrounding region, but the membrane should receive higher weight during training because that is where the mechanical response occurs.

---

## Step 6 — Normalize phase

Phase is wrapped.

Do not use ordinary MSE directly on the raw phase values.

Instead use a circular representation:

\[
(\cos\phi,\sin\phi)
\]

or, in our preferred representation, harmonic sine/cosine coefficients.

This avoids the artificial discontinuity at:

\[
-\pi \leftrightarrow +\pi.
\]

---

## Step 7 — Normalize intensity

Intensity has a much larger dynamic range than phase.

First use:

\[
I_{\log}=\log(1+I)
\]

then normalize using statistics calculated from the **training set only**.

---

# 5. TARGET REPRESENTATION

We do not want the diffusion model to generate 64 completely independent images.

The PMUT motion is periodic, so represent the complete vibration cycle using harmonic coefficients.

For phase:

\[
\Delta\phi(x,y,\theta)
=
\sum_{h=1}^{H}
[
C_h^\phi(x,y)\cos(h\theta)
+
S_h^\phi(x,y)\sin(h\theta)
].
\]

Similarly for log-intensity:

\[
\Delta I_{\log}(x,y,\theta)
=
\sum_{h=1}^{H}
[
C_h^I(x,y)\cos(h\theta)
+
S_h^I(x,y)\sin(h\theta)
].
\]

Start with:

```text
H = 1
```

and compare against:

```text
H = 2
H = 3
```

This converts a whole sequence into a small number of spatial maps.

For example, with `H=3`:

```text
Phase:
C1 S1 C2 S2 C3 S3

Intensity:
C1 S1 C2 S2 C3 S3
```

So the model ultimately learns about **12 spatial coefficient maps** rather than generating 64 unrelated images.

---

# 6. MODEL ARCHITECTURE

The complete model is:

```text
                    ELECTRICAL INPUT
                   V(t), I(t), ...
                         │
                         ▼
                Electrical Encoder
              1D CNN + Transformer
                         │
                         ▼
                  Electrical features
                         │
                         │
Frequency / voltage ─────┤
                         ▼
                   Metadata Encoder
                         │
                         │
Reference phase ─────────┤
Reference intensity ────┤
                         ▼
                  Spatial Encoder
                         │
                         ▼
                   Feature Fusion
                         │
                         ▼
                CONDITIONAL DIFFUSION
                         │
                  starts from noise
                         │
                         ▼
                 Denoising U-Net
                         │
                         ▼
                Harmonic coefficients
                         │
                         ▼
                  Harmonic decoder
                         │
                         ▼
             PHASE + INTENSITY RESPONSE
```

---

# 7. Electrical Encoder

The electrical waveform is first processed by a 1D neural network.

```text
V(t), I(t), ...
       ↓
1D convolution layers
       ↓
temporal features
       ↓
Transformer
       ↓
electrical feature vector/tokens
```

The purpose is to learn things such as:

```text
amplitude
frequency behaviour
electrical phase
harmonics
electrical response around resonance
```

We should not throw away the waveform and use only voltage and frequency unless a baseline experiment shows that this is sufficient.

---

# 8. Metadata Encoder

The scalar experimental parameters are passed through a small MLP.

Example:

```text
frequency
voltage
detuning
mode
       ↓
      MLP
       ↓
metadata embedding
```

This is then fused with the electrical features.

---

# 9. Reference Spatial Encoder

When reference DHM maps are available:

```text
reference intensity
reference phase
        ↓
CNN encoder
        ↓
spatial feature map
```

This tells the model where the membrane, electrodes and optical structures are.

This is particularly useful for reconstructing intensity.

For a pure electrical-only experiment, this branch can be removed and replaced with a learned device embedding.

---

# 10. Fusion

The three information sources are combined:

```text
Electrical features
+
Metadata features
+
Spatial/reference features
        ↓
Multimodal fusion
        ↓
Condition tokens
```

The diffusion model uses cross-attention to access these condition features while denoising the target.

Conceptually:

```text
noisy target
      +
electrical information
      +
metadata
      +
reference structure
      ↓
denoising network
```

---

# 11. Diffusion

This is the central part of the model.

Instead of directly predicting the final coefficient maps, we train the model to recover them from progressively noisier versions.

Let the clean target be:

\[
z_0
\]

where `z0` is the latent representation of the harmonic coefficient maps.

During training we add Gaussian noise:

\[
z_t
=
\sqrt{\bar{\alpha}_t}z_0
+
\sqrt{1-\bar{\alpha}_t}\epsilon
\]

where:

\[
\epsilon\sim N(0,I).
\]

The network receives:

```text
noisy z_t
+
time step t
+
electrical condition
+
metadata
+
reference condition
```

and predicts how to remove the noise.

After training, starting from pure noise:

\[
z_T\sim N(0,I)
\]

the model repeatedly denoises it until we obtain:

\[
z_0.
\]

That is the "noise → map" part of the project.

---

# 12. Why use a latent representation?

The original maps are:

```text
800 × 800
```

and a whole vibration sequence contains many such maps.

Diffusing directly over all pixels would be unnecessarily expensive and difficult with this relatively small dataset.

Instead:

```text
harmonic coefficient maps
        ↓
small convolutional autoencoder
        ↓
latent representation
```

The diffusion model works in this latent space.

After diffusion:

```text
latent
  ↓
decoder
  ↓
harmonic coefficient maps
```

---

# 13. Training / Backpropagation

Training happens in two main stages.

## Stage A — Train the harmonic autoencoder

Input:

```text
real harmonic coefficient maps
```

The encoder compresses them:

```text
maps → latent
```

and the decoder reconstructs them:

```text
latent → maps
```

We calculate reconstruction losses.

For example:

\[
L_{\text{map}}
=
\|H-\hat H\|_1
\]

plus spatial-gradient and rendered-frame losses.

Backpropagation updates:

```text
encoder weights
decoder weights
```

until the latent representation can accurately reconstruct the physical response.

---

## Stage B — Train the diffusion model

Take a real training acquisition:

```text
electrical data
+
metadata
+
reference information
+
real DHM target
```

Convert the DHM target to its harmonic coefficient representation and encode it into latent `z0`.

Then:

```text
z0
 ↓
add random noise
 ↓
zt
```

The diffusion model receives:

```text
zt
+
noise level
+
electrical condition
+
metadata
+
reference
```

and predicts the denoising direction.

Calculate:

\[
L_{\text{diffusion}}
=
\|v-v_\theta(z_t,t,C)\|^2.
\]

Then:

```text
loss
 ↓
backpropagation
 ↓
update diffusion network
 ↓
repeat
```

Initially keep the autoencoder fixed.

After the diffusion model works, the whole system can be fine-tuned jointly with a small learning rate.

---

# 14. Additional losses

The diffusion loss is the main loss, but the generated output should also obey the structure of the experiment.

Use additional losses for:

### Phase reconstruction

Compare generated and measured phase using circular error.

### Intensity reconstruction

Compare log-intensity rather than raw intensity.

### Spatial gradients

Make sure membrane boundaries and mode structures are preserved.

### Temporal consistency

The generated sequence must form a smooth periodic cycle.

### Harmonic consistency

The generated harmonic coefficients should reconstruct the measured frames accurately.

So conceptually:

\[
L_{\text{total}}
=
L_{\text{diffusion}}
+
\lambda_1L_{\text{phase}}
+
\lambda_2L_{\text{intensity}}
+
\lambda_3L_{\text{gradient}}
+
\lambda_4L_{\text{temporal}}.
\]

The exact weights are hyperparameters and should be determined experimentally.

---

# 15. OUTPUT DURING TRAINING

For a training condition, the model should reconstruct:

```text
Phase:
φ0, φ1, φ2, ..., φN

Intensity:
I0, I1, I2, ..., IN
```

where `N` is the number of requested stroboscopic phase positions.

From the phase sequence we can also calculate:

```text
displacement maps
amplitude map
vibration phase map
```

using the DHM calibration.

For the supplied example:

\[
z_{\mathrm{nm}}
=
\phi_{\mathrm{rad}}\times63.17.
\]

The exact calibration should be stored per acquisition/system rather than blindly hard-coded.

---

# 16. INFERENCE

After training there is **no backpropagation**.

We only perform the forward/generation process.

Given a new electrical measurement:

```text
INPUT

V(t)
I(t)
frequency
voltage
mode / detuning
optional reference phase/intensity
```

do:

## Step 1 — Preprocess

Apply the same preprocessing used during training:

```text
read
align
normalize
encode
```

---

## Step 2 — Encode the condition

```text
electrical data
      ↓
electrical encoder

frequency/voltage
      ↓
metadata encoder

reference DHM
      ↓
spatial encoder
```

Then fuse them:

```text
condition vector/tokens
```

---

## Step 3 — Start with random noise

Create:

\[
z_T\sim N(0,I).
\]

This is the starting point of diffusion generation.

---

## Step 4 — Denoise

The diffusion model repeatedly performs:

```text
noisy latent
      +
electrical condition
      ↓
U-Net
      ↓
less noisy latent
```

until:

```text
noise
 ↓
...
 ↓
clean latent
```

The clean latent represents the predicted PMUT harmonic response.

---

## Step 5 — Decode

The latent decoder converts:

```text
latent
 ↓
12 harmonic coefficient maps
```

or fewer if `H<3`.

---

## Step 6 — Generate the vibration cycle

For any requested vibration phase `θ`:

\[
\hat{\Delta\phi}(x,y,\theta)
=
\sum_h[
\hat C_h^\phi\cos(h\theta)
+
\hat S_h^\phi\sin(h\theta)
].
\]

The same operation generates the intensity response.

So we can generate:

```text
θ = 0°
θ = 5.625°
θ = 11.25°
...
θ = 354.375°
```

or any other requested phase positions.

---

# 17. INFERENCE FLOW IN ONE LINE

```text
Electrical input
      ↓
Preprocessing
      ↓
Electrical + metadata + optional reference encoders
      ↓
Condition
      ↓
Random noise
      ↓
Conditional diffusion denoising
      ↓
Latent response
      ↓
Harmonic decoder
      ↓
Phase/intensity coefficient maps
      ↓
Harmonic rendering
      ↓
PHASE MAPS + INTENSITY MAPS
```

---

# 18. What the final model is actually learning

The model is learning approximately:

\[
p(Y|E,M,S)
\]

where:

```text
E = electrical measurements
M = frequency/voltage/mode metadata
S = reference spatial information
Y = DHM phase + intensity response
```

This is better than simply learning:

\[
E\rightarrow Y
\]

because the model gets information about both:

```text
WHAT is driving the PMUT
```

and

```text
WHERE the optical structure is
```

---

# 19. Important limitation

The current dataset contains many image frames but relatively few independent experimental conditions.

Dataset 1:

```text
50 conditions
```

Dataset 2:

```text
51 conditions
```

So there are about:

```text
101 acquisition conditions
```

rather than tens of thousands of independent examples.

The frames belonging to one acquisition are highly correlated.

Therefore the train/validation/test split must be done **by acquisition condition**, not by individual frames.

---

# 20. First implementation

Do not immediately build the entire system.

Build it in this order:

```text
1. Read .bin files
        ↓
2. Build complete acquisition manifest
        ↓
3. Verify phase ordering/repetitions
        ↓
4. Extract harmonic coefficients
        ↓
5. Train deterministic electrical → phase baseline
        ↓
6. Add intensity
        ↓
7. Train harmonic autoencoder
        ↓
8. Add latent diffusion
        ↓
9. Add waveform encoder
        ↓
10. Add reference optical branch
        ↓
11. Add physics/consistency losses
```

This makes debugging much easier.

---

# 21. Final architecture summary

The final model should be thought of as:

```text
                 INPUT
                   │
        ┌──────────┼───────────┐
        │          │           │
   Electrical   Metadata   Reference DHM
        │          │           │
        ▼          ▼           ▼
   1D CNN +      MLP       CNN encoder
 Transformer       │           │
        │          │           │
        └──────────┼───────────┘
                   ▼
             Feature Fusion
                   │
                   ▼
          Conditional Diffusion
                   │
             starts from noise
                   │
                   ▼
           Latent representation
                   │
                   ▼
          Harmonic map decoder
                   │
                   ▼
         Phase + intensity maps
                   │
                   ▼
            Full vibration cycle
```

The key idea is:

> **Electrical data tells the model what mechanical state the PMUT is in; the diffusion model generates a plausible spatial response; the harmonic representation guarantees that the generated maps remain temporally coherent over the vibration cycle.**

---

# 22. Inference example

Suppose we receive:

```text
Voltage = 8 V
Frequency = 1.00652 MHz
Electrical waveform = measured HF2LI waveform
```

The pipeline is:

```text
V(t), I(t), 8 V, 1.00652 MHz
                ↓
            preprocessing
                ↓
        electrical encoder
                +
          metadata encoder
                ↓
         condition features
                ↓
          random Gaussian noise
                ↓
       diffusion denoising steps
                ↓
          latent PMUT response
                ↓
      harmonic coefficient decoder
                ↓
       C1,S1,C2,S2,... maps
                ↓
        evaluate at θ = 0°
                ↓
          predicted phase map
          predicted intensity map

repeat for θ = 5.625°, 11.25°, ...
                ↓
       complete predicted cycle
```

Nothing is backpropagated during inference. The trained network simply performs the learned reverse-diffusion process and decodes the resulting response.