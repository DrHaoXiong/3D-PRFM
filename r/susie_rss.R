#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (!(length(args) %in% c(5, 6))) {
  stop("usage: susie_rss.R <z.tsv> <ld.rds> <sample_size> <L> <output.rds> [shrinkage_lambda]")
}

if (!requireNamespace("susieR", quietly = TRUE)) {
  stop("The R package 'susieR' is required; no fallback implementation is used.")
}

z_path <- args[[1]]
ld_path <- args[[2]]
sample_size <- as.numeric(args[[3]])
L <- as.integer(args[[4]])
output_path <- args[[5]]
shrinkage_lambda <- if (length(args) == 6) as.numeric(args[[6]]) else 0
if (!is.finite(shrinkage_lambda) || shrinkage_lambda < 0 || shrinkage_lambda > 1) {
  stop("shrinkage_lambda must be in [0, 1]")
}

z_table <- read.delim(z_path, stringsAsFactors = FALSE, check.names = FALSE)
required <- c("variant_id", "z")
missing <- setdiff(required, names(z_table))
if (length(missing) > 0) {
  stop(paste("z table missing columns:", paste(missing, collapse = ", ")))
}

R <- readRDS(ld_path)
if (!is.matrix(R) || nrow(R) != nrow(z_table) || ncol(R) != nrow(z_table)) {
  stop("LD matrix dimensions must match the ordered z table")
}
R_original <- R
R <- (1 - shrinkage_lambda) * R_original + shrinkage_lambda * diag(nrow(R_original))

fit <- susieR::susie_rss(
  z = z_table$z,
  R = R,
  n = sample_size,
  L = L,
  estimate_residual_variance = FALSE
)

result <- list(
  variant_id = z_table$variant_id,
  alpha = fit$alpha,
  pip = susieR::susie_get_pip(fit),
  sets = susieR::susie_get_cs(fit, Xcorr = R, coverage = 0.95),
  shrinkage = list(
    transform = "R_lambda=(1-lambda)R+lambda*I",
    lambda = shrinkage_lambda,
    nearest_psd_prohibited = TRUE
  ),
  diagnostics = list(
    converged = isTRUE(fit$converged),
    iterations = length(fit$elbo),
    alpha_mass = rowSums(fit$alpha)
  ),
  fit = fit
)
saveRDS(result, output_path)
