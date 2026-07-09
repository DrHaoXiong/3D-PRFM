#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("usage: export_susie_credible_sets.R <fit.rds> <variants.tsv> <output.tsv>")
}
result <- readRDS(args[[1]])
variants <- read.delim(args[[2]], stringsAsFactors = FALSE)
if (!("variant_id" %in% names(variants))) {
  stop("variants table must contain variant_id")
}
sets <- result$sets
rows <- list()
if (!is.null(sets$cs) && length(sets$cs) > 0) {
  for (index in seq_along(sets$cs)) {
    signal_name <- names(sets$cs)[[index]]
    if (is.null(signal_name) || signal_name == "") {
      signal_name <- paste0("CS", index)
    }
    members <- sets$cs[[index]]
    component_index <- suppressWarnings(as.integer(sub("^.*?([0-9]+)$", "\\1", signal_name)))
    if (is.na(component_index)) {
      stop(paste("credible-set name does not identify a SuSiE component:", signal_name))
    }
    purity_row <- sets$purity[index, , drop = FALSE]
    purity <- if ("min.abs.corr" %in% colnames(purity_row)) {
      as.numeric(purity_row[1, "min.abs.corr"])
    } else {
      NA_real_
    }
    rows[[index]] <- data.frame(
      signal_id = signal_name,
      component_index = component_index,
      cs_id = paste0("CS", component_index),
      variant_id = variants$variant_id[members],
      member_order = seq_along(members),
      cs_purity = purity,
      cs_coverage = 0.95,
      stringsAsFactors = FALSE
    )
  }
}
if (length(rows) == 0) {
  output <- data.frame(
    signal_id = character(), component_index = integer(), cs_id = character(),
    variant_id = character(), member_order = integer(), cs_purity = numeric(),
    cs_coverage = numeric()
  )
} else {
  output <- do.call(rbind, rows)
}
write.table(output, args[[3]], sep = "\t", quote = FALSE, row.names = FALSE)
