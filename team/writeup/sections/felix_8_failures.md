AI-assisted draft, not yet reviewed by Felix. Drafted by Codex for Felix Krueckel.

## 8. Mistakes and honest failures

Official #6 improved the **held-out real dev diagnostic from 56.5 to 68.1** but scored **69.25 private**, below #4 at 72.91; its recipe-held-out synthetic teacher-presence AUC was already 0.456. We withdrew an early transfer estimate when we found that blend selection reused weights fitted with lockbox data. We required recipe-disjoint synthetic checks, grouped leave-one-out on real dev with twins held out together, and independent replay before promotion. Official #9 narrowly missed its preregistered improvement threshold; we submitted it as a disclosed deviation. These checks reduce, but cannot eliminate, selection bias.
