"""The Helion kernel grader: static checks, task specs with hidden shape families, paired timing statistics and
the compile/test/bench/profile interface. Everything here but `worker` is standard library; `worker` runs on the
GPU inside the Halo image with Helion importable."""
