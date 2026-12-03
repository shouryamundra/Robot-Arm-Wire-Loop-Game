# Problem, claims with proofs, next step (2026-11-28)

## Problem
From depth views, output ring poses q(s) that take the ring from the rod's base off its free end without contact. Rod = all points within r = D/2 of an unknown curve gamma. Ring: hole radius a, outer radius b, height h. c = a - r.

Assumptions: A1 constant D. A2 a ring centred on one strand clears all other strands, so non-neighbouring strands are >= b + r apart. A3 (optional) bend radius >= rho. A4 nothing moves before contact.

## Claim 1: a good enough curve estimate IS the trajectory
q(s) = (centre gamma_hat(s), axis = its tangent) is contact-free if e + h^2/(8 rho) + (h/2) beta + x < c
(e position error, beta axis error, x execution/calibration error).
Proof (small-bend): contact needs a rod point with |axial| <= h/2 and radial offset >= a - r from the ring axis. Within arc distance h/2 a curve leaves its tangent by <= (h/2)^2/(2 rho) = h^2/(8 rho); the estimate adds <= e, axis error <= (h/2) beta, execution <= x. Other strands are cleared by A2. QED. So no search planner is needed; the problem is bounding e along the whole rod.
Without A3 the bend term comes from the measured curvature of visible rod only.

## Claim 2: no algorithm can fix a hidden section that matters
Proof: let gamma1, gamma2 differ only where hidden behind seen surfaces. They give the same images, so any method outputs the same trajectory for both. If at some section they differ by more than 2c, the ring (centre allowed within c of the rod) cannot satisfy both there. So it fails on one. QED. Depth precision or a better network cannot help; only a prior or another view.

## Claim 3: with a bend bound, short hidden sections are harmless
Ends and end directions of a hidden run of length L known, |curvature| <= 1/rho, small-bend: the middle value is off by at most L^2/(16 rho).
Proof: zero offset and slope at both ends, |y''| <= 1/rho; the extreme is y'' = +,-,-,+ on quarters, giving y(L/2) = L^2/(16 rho) (checked numerically). QED.
Harmless if L <= sqrt(16 rho m), m = c - bend - tilt - x. Example (a=20 ASSUMED, r=5, h=20, rho=30 assumed, beta=5 deg, x=4.4 unmeasured): m = 8.1 mm, L <= ~62 mm (at this length the small-bend approximation is rough). Supersedes the earlier 35 mm, which ignored end directions. Without A3: no bound.

## Claim 4: a hidden section is detectable, with one exception
Visibility along a continuous curve changes only where a nearer surface crosses it in the image. So the traced rod either (a) ends with only farther pixels beyond it (true tip), (b) ends next to nearer pixels (hidden continuation possible), or (c) resumes after a jump; strand over strand, by A2 the depth jump is >= sqrt((b+r)^2 - D^2) = 39 mm (lab), well above ~5 mm depth error.
Exception: rod continuing straight away inside the silhouette of its own visible end. Condition: depth correct at edges (FFS invents depth where one lens cannot see: untested).

## Claim 5: viewpoint change needed to uncover strand-behind-strand
A view rotated by alpha, across the occluding strand (angle phi to the displacement), shifts the hidden strand by about delta sin(alpha) sin(phi). Fully uncovering needs > D; delta >= b + r (A2). At phi = 90 deg: alpha >= asin(D/(b+r)) = 14.5 deg lab (13 cm at 0.5 m), 19.5 deg for D=20, b=50 assumed (17 cm). Displacement along the occluder (phi = 0) uncovers nothing. Rod curving along the view ray is not covered by this proof.

## Hardware
Not needed to produce or check a trajectory. A new viewpoint is needed only after a detected hidden section longer than the Claim 3 limit (any length without A3). Move the camera (direction chosen after seeing the gap), or, if it cannot move or moving costs too much (gap rate p x move time), a second unit 13-17 cm to the side; views merged in 3D, no cross stereo.

## Next steps considered
- A: gap detector (Claim 4) on one view + ~20 captures posed to self-occlude; outputs misses, false alarms, p.
- B: measure margin terms (tape dims, x, rho). Needs the user and robot.
- C: second camera + calibration.
Pick A. C's value is p x move time and p is unknown until A. A is needed under both hardware choices and needs no new input or hardware. B is the main risk to m (if m <= 0 nothing else matters) and should follow as soon as dimensions are given.
