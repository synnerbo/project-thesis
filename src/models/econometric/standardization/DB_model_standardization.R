library(data.table)

# --- Load dataset ------------------------------------------------------
wti_path <- "data/wti_cleaned.csv"
D <- fread(wti_path)
out_dir  <- "src/predictions"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

# Ensure Date is Date type and sorted
D[, Date := as.Date(Date)]
setorder(D, Date)

WINDOW_SIZE <- 2000  # Set rolling window size

# Quick check
str(D)
head(D)

# --- Feature inclusion flags ------------------------------------------
include_IV     <- TRUE
include_IS     <- TRUE
include_IK     <- TRUE
include_SLOPE  <- TRUE  

# --- Dynamically build feature set ------------------------------------
feature_list <- c()
if (include_IV)    feature_list <- c(feature_list, "IV")
if (include_IS)    feature_list <- c(feature_list, "IS")
if (include_IK)    feature_list <- c(feature_list, "IK")
if (include_SLOPE) feature_list <- c(feature_list, "Slope")

cat("Included features:", paste(feature_list, collapse = ", "), "\n")

# Generate a version name automatically
version <- paste(feature_list, collapse = "_")
cat("Version:", version, "\n")

# --- Quantile / ES levels ---------------------------------------------
ES <- c(0.01, 0.025, 0.05, 0.165, 0.835, 0.95, 0.975, 0.99)


# --- Dimitriadis & Bayer model function -------------------------------
DB_WTI <- function(dt, feature_list, EW = WINDOW_SIZE, ES_levels = ES, nc = 8) {
  library(esreg)
  library(parallel)
  library(pbapply)
  library(data.table)

  # ---- single-window forecaster (WITH feature importance) ------------
  t_forecast_QES_DB <- function(y, x, alpha) {
    if (!("matrix" %in% class(x))) x <- as.matrix(x)
    chng <- FALSE
    if (alpha > 0.5) { 
      y     <- -y
      #x     <- -x
      alpha <- 1 - alpha
      chng  <- TRUE 
    }
    win <- length(y) - 1L

    # --- Split into training and forecast part ---
    x_train <- x[1:win, , drop = FALSE]
    x_pred  <- x[win + 1L, , drop = FALSE]

    # --- Rolling standardization (no leakage) ---
    mu_train <- colMeans(x_train, na.rm = TRUE)
    sd_train <- apply(x_train, 2, sd, na.rm = TRUE)
    sd_train[sd_train == 0] <- 1  # avoid divide-by-zero

    x_train_sc <- sweep(x_train, 2, mu_train, "-")
    x_train_sc <- sweep(x_train_sc, 2, sd_train, "/")

    x_pred_sc  <- sweep(x_pred,  2, mu_train, "-")
    x_pred_sc  <- sweep(x_pred_sc, 2, sd_train, "/")

    # Fit DB model using default interface 
    fit <- esreg::esreg(
      xq    = x_train_sc,
      xe    = x_train_sc,     
      y     = y[1:win],
      alpha = alpha
    )

    # --- Predict VaR & ES for standardized x_pred ---
    x_pred_sc_vec <- as.numeric(x_pred_sc)
    design_vec    <- c(1, x_pred_sc_vec)  # intercept + x

    q <- as.numeric(design_vec %*% fit$coefficients_q)
    e <- as.numeric(design_vec %*% fit$coefficients_e)

    out <- data.frame(y = y[win + 1L], q = q, e = e)
    if (chng) out <- -out

    # ---------- NEW: feature importance for VaR part -------------------
    # drop intercept, keep slope coefficients:
    beta_q <- as.numeric(fit$coefficients_q)[-1]

    # contributions |beta_j * x_{t,j}| on standardized training data
    contrib <- abs(sweep(x_train_sc, 2, beta_q, `*`))   # matrix win x p
    I       <- colMeans(contrib, na.rm = TRUE)
    share   <- I / (sum(I) + 1e-12)
    # -------------------------------------------------------------------

    list(
      pred  = out,   # data.frame(y,q,e)
      I     = I,     # numeric vector, length p
      share = share  # normalized shares
    )
  }

  # ---- Rolling wrapper over all dates for one alpha ------------------
  t_roll_QES_DB <- function(y, x, dates, alpha, windowSize = EW, nc = 8) {
    df <- data.frame(date = dates, y = y, x)

    cl <- makePSOCKcluster(nc)
    on.exit(stopCluster(cl), add = TRUE)

    clusterExport(
      cl,
      c("t_forecast_QES_DB", "df", "alpha", "windowSize"),
      envir = environment()
    )

    # each element: list(pred = ..., I = ..., share = ...)
    res_list <- pblapply(
      (windowSize + 1):nrow(df),
      function(i) {
        # block indices: length = windowSize + 1
        block_idx <- (i - windowSize):i
        yy <- df[block_idx, 2]         # y
        xx <- df[block_idx, -(1:2)]    # X matrix
        t_forecast_QES_DB(y = yy, x = xx, alpha = alpha)
      },
      cl = cl
    )

    # ----- combine predictions -----
    pred_list <- lapply(res_list, `[[`, "pred")
    pred_dt   <- rbindlist(pred_list)
    pred_dt   <- data.table(
      date = df$date[(windowSize + 1):nrow(df)],
      pred_dt
    )

    # ----- combine importances -----
    feat_names <- colnames(df)[-(1:2)]  # same order as x columns
    imp_list <- lapply(seq_along(res_list), function(k) {
      res_k <- res_list[[k]]
      I     <- res_k$I
      share <- res_k$share
      data.table(
        Feature    = feat_names,
        importance = as.numeric(I),
        share      = as.numeric(share),
        Date       = df$date[windowSize + k]
      )
    })
    imp_dt <- rbindlist(imp_list)

    list(pred = pred_dt, imp = imp_dt)
  }

  # ---- Extract relevant columns from dt ------------------------------
  y     <- dt$LogReturn
  x     <- as.matrix(dt[, ..feature_list])
  dates <- dt$Date

  # ---- container for feature importance over all ES levels -----------
  fi_list <- list()
  fi_idx  <- 1L

  # ---- Loop over ES levels, run rolling DB, store VaR/ES -------------
  for (es in ES_levels) {
    cat("Running ES level:", es, "\n")
    roll_res <- t_roll_QES_DB(y, x, dates, alpha = es, windowSize = EW, nc = nc)

    tmp       <- roll_res$pred
    tmp_imp   <- roll_res$imp

    var_col <- paste0("DB_", es)
    es_col  <- paste0("DB_ES_", es)

    dt[Date %in% tmp$date, (var_col) := tmp$q]
    dt[Date %in% tmp$date, (es_col)  := tmp$e]

    # --- collect feature importance for this ES level -----------------
    tmp_imp[, Alpha := sprintf("%.3f", es)]
    tmp_imp[, Model := version]
    fi_list[[fi_idx]] <- tmp_imp
    fi_idx <- fi_idx + 1L
    # ------------------------------------------------------------------

    # --- Sanity checks: enforce sign + ES/VaR ordering ----------------
    if (es < 0.5) {
      # Left tail: VaR should be negative, ES ≤ VaR
      dt[get(var_col) > 0, (var_col) := -1e-4]
      dt[get(es_col) > get(var_col),
         c(var_col, es_col) := .(
           shift(get(var_col), 1L, type = "lag"),
           shift(get(es_col), 1L, type = "lag")
         )]
    } else {
      # Right tail: VaR should be positive, ES ≥ VaR
      dt[get(var_col) < 0, (var_col) :=  1e-4]
      dt[get(es_col) < get(var_col),
         c(var_col, es_col) := .(
           shift(get(var_col), 1L, type = "lag"),
           shift(get(es_col), 1L, type = "lag")
         )]
    }
  }

  # ---- Enforce monotonicity across VaR/ES levels (no crossing) ----
  EPS_MONO <- 1e-4

  # split ES-levels into left and right tail
  left_levels  <- ES_levels[ES_levels < 0.5]
  right_levels <- ES_levels[ES_levels > 0.5]

  # corresponding column names in dt
  var_cols_left   <- paste0("DB_",     left_levels)
  var_cols_right  <- paste0("DB_",     right_levels)

  # helper: enforce non-decreasing sequence in a numeric vector
  enforce_monotone <- function(xvec, eps = EPS_MONO) {
    for (k in 2:length(xvec)) {
      if (is.na(xvec[k]) || is.na(xvec[k-1])) next
      if (xvec[k] < xvec[k-1]) {
        xvec[k] <- xvec[k-1] + eps
      }
    }
    xvec
  }

  # apply row-wise to left-tail VaR
  if (all(var_cols_left %in% names(dt))) {
    dt[, (var_cols_left) := as.data.table(
      t(apply(.SD, 1, enforce_monotone))
    ), .SDcols = var_cols_left]
  }

  # apply row-wise to right-tail VaR
  if (all(var_cols_right %in% names(dt))) {
    dt[, (var_cols_right) := as.data.table(
      t(apply(.SD, 1, enforce_monotone))
    ), .SDcols = var_cols_right]
  }

  # ---- SAVE FEATURE IMPORTANCE HISTORY -------------------------------
  if (length(fi_list) > 0) {
    fi_all <- rbindlist(fi_list, use.names = TRUE, fill = TRUE)
    feature_importance_out_dir <- file.path("src/save_models/DB_feature_importance")
    if (!dir.exists(feature_importance_out_dir)) {
      dir.create(feature_importance_out_dir, recursive = TRUE)
}
    fi_out <- file.path(feature_importance_out_dir, sprintf("feature_importance_DB_fix%s.csv", version))
    fwrite(fi_all, fi_out)
    cat("Saved DB feature-importance history to:", normalizePath(fi_out), "\n")
  }

  return(dt)
}

# --- Run model ---------------------------------------------------------
results <- DB_WTI(D, feature_list = feature_list)

# --- Save results dynamically -----------------------------------------
outfile <- file.path(out_dir, sprintf("DB_STANDARDIZED_fix%s.csv", version))
fwrite(results, outfile)

cat("Finished! Saved results to:", normalizePath(outfile), "\n")