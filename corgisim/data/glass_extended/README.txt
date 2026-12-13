Glass index tables extended to 1.25 um for the *_leak bandpasses.
Same format as roman_preflight_proper v3.0 preflight_data/glass/*_index.txt (lambda um, n); the 0.40-0.95 um
points are copied verbatim, longer wavelengths (0.9555-1.25 um, 5.5 nm steps) come from the Zemax catalog
dispersion formulas (lambda in um):
  SILICA: misc.agf SILICA (Handbook of Optics = Malitson 1965), Sellmeier, 0.21-3.71 um
    n^2 - 1 = sum B_i lam^2 / (lam^2 - C_i); B = 0.6961663, 0.4079426, 0.8974794; C = 4.679148e-3, 1.351206e-2, 97.934
  S-BSL7R: OHARA_230113_CATALOG.AGF S-BSL7R, Sellmeier, 0.365-2.325 um
    n^2 - 1 = sum B_i lam^2 / (lam^2 - C_i); B = 1.2548226, 1.51111808e-2, 1.01493883; C = 8.05680214e-3, 5.29921282e-2, 103.37269
  PBM2R: ohara.agf PBM2 (PBM2R not in the catalogs; the non-browning R variant shares the nominal index), Schott, 0.30-2.40 um
    n^2 = a0 + a1 lam^2 + a2 lam^-2 + a3 lam^-4 + a4 lam^-6 + a5 lam^-8; a = 2.5569657, -9.7056299e-3, 2.134251e-2, 1.2399367e-3, -7.4499334e-5, 7.145644e-6
each offset by a constant (the table minus the formula at 0.95 um) so the join is continuous.
