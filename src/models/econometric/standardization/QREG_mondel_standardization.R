suppressPackageStartupMessages({
  library(data.table)
  library(quantreg)
  library(pbapply)
})
 
## ---------------- CONFIG ----------------
 
wti_path <- "data/WTI_cleaned.csv"
out_dir  <- "src/predictions"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)
 
DATE_COL        <- "Date"
TARGET_COL      <- "LogReturn"
WINDOW_SIZE     <- 2000L
OOS_START_DATE  <- as.Date("2014-12-31")
 
# feature switches (from your config)
include_IV     <- TRUE
include_IS     <- TRUE
include_IK     <- TRUE
include_SLOPE  <- TRUE
 
# ------------------------------------------------------------
# Define quantile grid
# ------------------------------------------------------------
 
ES_QUANTILES <- c(0.01, 0.025, 0.05, 0.165, 0.835, 0.95, 0.975, 0.99)
p <- 5  # number of quantiles per ES tail
 
# Build quantile grid symmetrically
quantile_levels <- c()
for (es in ES_QUANTILES) {
  if (es < 0.5) {
    # Left tail: go downwards toward 0
    new_q <- es - (es * (0:(p-1)) / p)
  } else {
    # Right tail: go upwards toward 1
    new_q <- es + ((1 - es) * (0:(p-1)) / p)
  }
  quantile_levels <- c(quantile_levels, new_q)
}
 
# Ensure sorted unique quantiles
quantile_levels <- sort(unique(round(quantile_levels, 3)))
 
cat("Quantile levels used:\n", paste(quantile_levels, collapse = ", "), "\n")
 
 
# epsilon used to fix quantile crossings 
EPS <- 1e-4
 
## helper: choose feature columns
feature_list <- c()
if (include_IV)     feature_list <- c(feature_list, "IV")
if (include_IS)     feature_list <- c(feature_list, "IS")
if (include_IK)     feature_list <- c(feature_list, "IK")
if (include_SLOPE)  feature_list <- c(feature_list, "Slope")
 
cat("Included features:", paste(feature_list, collapse = ", "), "\n")
 
## ---------------- DATA LOAD ----------------
 
dt <- fread(wti_path)
 
# enforce types
dt[[DATE_COL]]   <- as.Date(dt[[DATE_COL]])
dt[[TARGET_COL]] <- as.numeric(dt[[TARGET_COL]])
for (f in feature_list) {
  dt[[f]] <- as.numeric(dt[[f]])
}
 
# sort by date just in case
setorder(dt, Date)
 
## ---------------- ROLLING FORECAST LOOP ----------------
# We'll roll a WINDOW_SIZE-length window,
# fit rq() for each tau,
# then predict 1-step-ahead (t+1).
 
all_preds <- list()
 
for (t_end in seq(WINDOW_SIZE +1L, nrow(dt))) {
 
  t_start <- t_end - WINDOW_SIZE 
  train_idx <- t_start:(t_end-1L)
 
  pred_feat_idx   <- t_end        # features from day t
  true_target_idx <- t_end        # LogReturn[t] == return of day t+1

  train_y <- dt[[TARGET_COL]][train_idx]
  train_X <- as.matrix(dt[train_idx, ..feature_list])
  pred_X  <- as.matrix(dt[pred_feat_idx, ..feature_list])
 
  # --- Rolling standardization (no leakage) ---
  mu_train <- colMeans(train_X, na.rm = TRUE)
  sd_train <- apply(train_X, 2, sd, na.rm = TRUE)
  sd_train[sd_train == 0] <- 1  # avoid divide-by-zero

  train_X_scaled <- sweep(train_X, 2, mu_train, "-")
  train_X_scaled <- sweep(train_X_scaled, 2, sd_train, "/")

  pred_X_scaled <- sweep(pred_X, 2, mu_train, "-")
  pred_X_scaled <- sweep(pred_X_scaled, 2, sd_train, "/")

  train_X_scaled <- as.data.frame(train_X_scaled)
  pred_X_scaled  <- as.data.frame(pred_X_scaled)

  colnames(train_X_scaled) <- feature_list
  colnames(pred_X_scaled)  <- feature_list

  # store results for this forecast date
  pred_row <- list(
    Date  = dt[[DATE_COL]][t_end],
    TrueY = dt[[TARGET_COL]][true_target_idx]
  )  

  # --- Fit and predict quantiles on standardized data ---
  for (tau in quantile_levels) {
    fit_tau <- rq(train_y ~ ., tau = tau, data = train_X_scaled)
    qhat    <- as.numeric(predict(fit_tau, newdata = pred_X_scaled))
    pred_row[[sprintf("Quantile_%0.3f", tau)]] <- qhat
  }
 
  all_preds[[length(all_preds) + 1L]] <- pred_row
}
 
pred_dt <- rbindlist(all_preds, fill = TRUE)
 
## ---------------- ENFORCE MONOTONICITY (NO QUANTILE CROSSINGS) ----------------
# rule: for increasing tau sequence, Quantile_tau must be nondecreasing.
# If Quantile_tau[k] < Quantile_tau[k-1], bump it up to prev + EPS.
 
qcols <- sprintf("Quantile_%0.3f", quantile_levels)
 
enforce_monotone <- function(xvec, eps = EPS, debug = FALSE) {
  # xvec is numeric vector of quantile forecasts in same order as quantile_levels
  adjusted <- FALSE
  for (k in 2:length(xvec)) {
    if (!is.na(xvec[k]) && !is.na(xvec[k-1])) {
      if (xvec[k] < xvec[k-1]) {
        xvec[k] <- xvec[k-1] + eps
        adjusted <- TRUE
      }
    }
  }
  if (debug && adjusted) {
    cat("Monotonicity fix applied to one row\n")
  }
  xvec
}
 
pred_dt[, (qcols) := {
  fixed <- enforce_monotone(as.numeric(.SD), debug = TRUE)
  as.list(fixed)
}, .SDcols = qcols, by = seq_len(nrow(pred_dt))]
 
## ---------------- COMPUTE ES FROM VaR ----------------
 
# Define which ES levels to report
ES_left_levels  <- c(0.010, 0.025, 0.050, 0.165)
ES_right_levels <- c(0.835, 0.950, 0.975, 0.990)
 
p_es <- 5L
 
compute_ES_row <- function(qrow_named, debug = FALSE, verbose = FALSE) {
  taus <- as.numeric(sub("Quantile_", "", names(qrow_named)))
  qvals <- as.numeric(qrow_named)
  out <- list()
 
  # ES approximated using the 5 specific quantiles for each alpha
  for (alpha in ES_left_levels) {
    # left-tail quantiles used for this ES
    use_taus <- alpha - (alpha * (0:(p_es - 1)) / p_es)
    vals <- qvals[taus %in% round(use_taus, 3)]
    out[[sprintf("ES_%0.3f", alpha)]] <- mean(vals, na.rm = TRUE)
 
    if (debug && verbose) {
      cat(sprintf("[Left α = %.3f] using %d quantiles (min=%.3f, max=%.3f)\n",
                  alpha, length(vals), min(use_taus), max(use_taus)))
    }
  }
 
  for (alpha in ES_right_levels) {
    # right-tail quantiles used for this ES
    use_taus <- alpha + ((1 - alpha) * (0:(p_es - 1)) / p_es)
    vals <- qvals[taus %in% round(use_taus, 3)]
    out[[sprintf("ES_%0.3f", alpha)]] <- mean(vals, na.rm = TRUE)
 
    if (debug && verbose) {
      cat(sprintf("[Right α = %.3f] using %d quantiles (min=%.3f, max=%.3f)\n",
                  alpha, length(vals), min(use_taus), max(use_taus)))
    }
  }
 
  if (debug && !verbose) {
    cat(".")  # just a dot per row processed (compact progress marker)
  }
 
  out
}
 
es_list <- apply(
  pred_dt[, ..qcols],
  1,
  function(qrow) compute_ES_row(qrow_named = qrow)
)
 
# bind ES columns back
ES_cols_unique <- unique(unlist(lapply(es_list, names)))
 
for (col in ES_cols_unique) {
  pred_dt[[col]] <- vapply(es_list, function(x) x[[col]], numeric(1))
}
cat("ES columns added:", paste(ES_cols_unique, collapse = ", "), "\n")
 
 
## ---------------- FILTER OOS PERIOD ----------------
final_dt <- pred_dt[Date >= OOS_START_DATE]
 
## ---------------- SAVE ----------------
version <- if (length(feature_list)) paste(feature_list, collapse = "_") else "NO_FEATURES"
outfile <- file.path(out_dir, sprintf("QR_STANDARDIZED_%s.csv", version))
fwrite(final_dt, outfile)
 
cat("Done. Wrote:", outfile, "\n")
print(head(final_dt))
 
 
 