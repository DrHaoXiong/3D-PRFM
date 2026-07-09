#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 8) {
  stop("usage: susie_shrinkage_grid.R <matrix.bin> <nvar> <z.tsv> <sample_size> <L> <lambdas_csv> <variants.tsv> <output_dir>")
}
if (!requireNamespace("susieR", quietly = TRUE)) {
  stop("susieR is required")
}

matrix_path <- args[[1]]
nvar <- as.integer(args[[2]])
z_path <- args[[3]]
sample_size <- as.numeric(args[[4]])
L <- as.integer(args[[5]])
lambdas <- as.numeric(strsplit(args[[6]], ",", fixed = TRUE)[[1]])
variant_path <- args[[7]]
output_dir <- args[[8]]
if (any(!is.finite(lambdas)) || any(lambdas < 0) || any(lambdas > 1)) {
  stop("all lambdas must be in [0, 1]")
}
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

values <- readBin(matrix_path, what = "double", n = nvar * nvar,
                  size = 8, endian = "little")
if (length(values) != nvar * nvar) {
  stop("matrix binary has the wrong length")
}
R <- matrix(values, nrow = nvar, ncol = nvar, byrow = TRUE)
z_table <- read.delim(z_path, stringsAsFactors = FALSE)
variant_table <- read.delim(variant_path, stringsAsFactors = FALSE)
if (nrow(z_table) != nvar || nrow(variant_table) != nvar) {
  stop("ordered inputs do not match nvar")
}

summaries <- list()
for (index in seq_along(lambdas)) {
  lambda <- lambdas[[index]]
  tag <- sprintf("%.3f", lambda)
  R_lambda <- (1 - lambda) * R + lambda * diag(nvar)
  fit <- susieR::susie_rss(
    z = z_table$z,
    R = R_lambda,
    n = sample_size,
    L = L,
    estimate_residual_variance = FALSE,
    max_iter = 1000,
    tol = 1e-3,
    verbose = FALSE
  )
  sets <- susieR::susie_get_cs(fit, Xcorr = R_lambda, coverage = 0.95)
  pip <- susieR::susie_get_pip(fit)
  write.table(
    data.frame(variant_id = variant_table$variant_id, pip = pip),
    file.path(output_dir, paste0("lambda_", tag, ".pip.tsv")),
    sep = "\t", quote = FALSE, row.names = FALSE
  )
  cs_count <- if (is.null(sets$cs)) 0L else length(sets$cs)
  purity_min <- NA_real_
  if (!is.null(sets$purity) && nrow(sets$purity) > 0) {
    purity_min <- min(sets$purity[, "min.abs.corr"], na.rm = TRUE)
  }
  alpha_mass <- rowSums(fit$alpha)
  alpha <- as.data.frame(fit$alpha)
  names(alpha) <- variant_table$variant_id
  alpha$signal_index <- seq_len(nrow(alpha))
  alpha <- alpha[, c("signal_index", variant_table$variant_id)]
  write.table(
    alpha, file.path(output_dir, paste0("lambda_", tag, ".alpha.tsv")),
    sep = "\t", quote = FALSE, row.names = FALSE
  )
  cs_rows <- list()
  if (!is.null(sets$cs) && length(sets$cs) > 0) {
    for (cs_index in seq_along(sets$cs)) {
      signal_name <- names(sets$cs)[[cs_index]]
      component_index <- suppressWarnings(as.integer(sub("^.*?([0-9]+)$", "\\1", signal_name)))
      if (is.na(component_index)) {
        stop(paste("credible set cannot be mapped to component:", signal_name))
      }
      members <- sets$cs[[cs_index]]
      purity <- as.numeric(sets$purity[cs_index, "min.abs.corr"])
      cs_rows[[cs_index]] <- data.frame(
        signal_id = signal_name,
        component_index = component_index,
        cs_id = paste0("CS", component_index),
        variant_id = variant_table$variant_id[members],
        member_order = seq_along(members),
        cs_purity = purity,
        cs_coverage = 0.95,
        stringsAsFactors = FALSE
      )
    }
  }
  cs_table <- if (length(cs_rows) == 0) {
    data.frame(
      signal_id = character(), component_index = integer(), cs_id = character(),
      variant_id = character(), member_order = integer(), cs_purity = numeric(),
      cs_coverage = numeric()
    )
  } else {
    do.call(rbind, cs_rows)
  }
  write.table(
    cs_table, file.path(output_dir, paste0("lambda_", tag, ".cs.tsv")),
    sep = "\t", quote = FALSE, row.names = FALSE
  )
  summaries[[index]] <- data.frame(
    lambda = lambda,
    converged = isTRUE(fit$converged),
    iterations = length(fit$elbo),
    credible_set_count = cs_count,
    minimum_cs_purity = purity_min,
    minimum_alpha_row_sum = min(alpha_mass),
    maximum_alpha_row_sum = max(alpha_mass),
    retained_alpha_mass_status = "computed_postfit_from_variant_qc_by_python_exporter"
  )
  if (index == 1) {
    write.table(
      alpha, file.path(output_dir, "selected.alpha.tsv"),
      sep = "\t", quote = FALSE, row.names = FALSE
    )
    saveRDS(
      list(
        fit = fit, sets = sets,
        shrinkage = list(
          transform = "R_lambda=(1-lambda)R+lambda*I",
          lambda = lambda,
          nearest_psd_prohibited = TRUE
        )
      ),
      file.path(output_dir, "selected.fit.rds")
    )
  }
}
write.table(
  do.call(rbind, summaries), file.path(output_dir, "grid.summary.tsv"),
  sep = "\t", quote = FALSE, row.names = FALSE
)
