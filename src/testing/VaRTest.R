
## Run Kupiec (1995) and Christoffersen (1998) VaR backtests using rugarch::VaRTest
## across all CSVs under src/results/standardized_results.


library(data.table)
library(tools)
library(rugarch)

## ----------------------------------------------------------------------
## CONFIG
## ----------------------------------------------------------------------

DATA_DIR       <- "src/results/standardized_results"
TEST_SIG_LEVEL <- 0.025                 # significance
CONF_LEVEL     <- 1 - TEST_SIG_LEVEL  

# Quantile levels to test (on the RETURN scale)
var_levels <- c(0.01, 0.025, 0.05, 0.95, 0.975, 0.99)

# DB model column name map
db_col_map <- c(
  "0.01"  = "DB_0.01",
  "0.025" = "DB_0.025",
  "0.05"  = "DB_0.05",
  "0.95"  = "DB_0.95",
  "0.975" = "DB_0.975",
  "0.99"  = "DB_0.99"
)

## ----------------------------------------------------------------------
## Helper: correct VaR column name per file/quantile
## ----------------------------------------------------------------------

get_var_column_name <- function(cols, p, is_db) {
  if (!is_db) {
    # Standard models: Quantile_0.xxx (three decimals)
    p_str <- formatC(p, format = "f", digits = 3)
    cname <- paste0("Quantile_", p_str)
    if (cname %in% cols) return(cname)
    return(NA_character_)
  } else {
    # DB model: DB_0.01, DB_0.025, DB_0.05, DB_0.95, DB_0.975, DB_0.99
    key <- as.character(p)
    if (!key %in% names(db_col_map)) return(NA_character_)
    cname <- db_col_map[[key]]
    if (cname %in% cols) return(cname)
    return(NA_character_)
  }
}

## ----------------------------------------------------------------------
## Find all CSVs
## ----------------------------------------------------------------------

files <- list.files(
  path       = DATA_DIR,
  pattern    = "\\.csv$",
  full.names = TRUE,
  recursive  = TRUE
)

if (length(files) == 0L) {
  stop("No CSV files found under ", DATA_DIR)
}

## ----------------------------------------------------------------------
## Long-format results table
## ----------------------------------------------------------------------

results <- data.table(
  Model           = character(),
  QuantileProb    = numeric(),   # 0.01, 0.025, ...
  Tail            = character(), # "left" / "right"
  AlphaTail       = numeric(),   # tail prob used in test (0.01, 0.025, ...)
  HitRate         = numeric(),   # exceedances / N
  Exceedances     = integer(),   # #exceedances
  N               = integer(),   # sample size
  Kupiec_LR       = numeric(),
  Kupiec_pvalue   = numeric(),
  Kupiec_Pass     = logical(),
  Indep_LR        = numeric(),
  Indep_pvalue    = numeric(),
  Indep_Pass      = logical(),
  CC_LR           = numeric(),
  CC_pvalue       = numeric(),
  CC_Pass         = logical()
)

## ----------------------------------------------------------------------
## Main loop over files
## ----------------------------------------------------------------------

for (f in files) {
  cat("Processing:", f, "\n")
  dt   <- fread(f)
  cols <- names(dt)

  model_name <- file_path_sans_ext(basename(f))

  # Detect DB vs standard
  is_db <- any(grepl("^DB_0\\.01$", cols)) || "LogReturn" %in% cols

  # Realized returns
  if ("TrueY" %in% cols) {
    y_raw <- dt[["TrueY"]]
  } else if ("LogReturn" %in% cols) {
    y_raw <- dt[["LogReturn"]]
  } else {
    warning("No 'TrueY' or 'LogReturn' column in file: ", f, " -> skipping.")
    next
  }

  for (p in var_levels) {

    var_col <- get_var_column_name(cols, p, is_db)
    if (is.na(var_col)) {
      warning("VaR column for p = ", p, " not found in ", f,
              " (DB = ", is_db, ").")
      next
    }

    VaR_raw <- dt[[var_col]]

    ## --- LEFT vs RIGHT TAIL LOGIC ------------------------------------
    if (p < 0.5) {
      # Lower quantiles: left tail at level p
      tail_side  <- "left"
      alpha_tail <- p
      actual     <- y_raw
      VaR        <- VaR_raw
    } else {
      # Upper quantiles: right tail at level (1 - p)
      # Work with losses L = -R so exceedance is again "worse than VaR"
      tail_side  <- "right"
      alpha_tail <- 1 - p
      actual     <- -y_raw
      VaR        <- -VaR_raw
    }

    # Exceedance indicator (in the loss space)
    exceed_indicator <- actual < VaR

    # Remove NAs
    cc <- is.finite(actual) & is.finite(VaR)
    actual <- actual[cc]
    VaR    <- VaR[cc]
    exceed_indicator <- exceed_indicator[cc]

    N_obs <- length(actual)
    if (N_obs == 0L) {
      warning("No finite observations for p = ", p, " in file ", f)
      next
    }

    nexceed  <- sum(exceed_indicator)
    hit_rate <- nexceed / N_obs

    ## --- RUN THE TEST -----------------------------------------------
    test_res <- tryCatch(
      VaRTest(alpha = alpha_tail,
              actual = as.numeric(actual),
              VaR    = as.numeric(VaR),
              conf.level = CONF_LEVEL),
      error = function(e) {
        warning("VaRTest error for model ", model_name,
                ", p = ", p, ": ", conditionMessage(e))
        NULL
      }
    )
    ## -----------------------------------------------------------------

    if (is.null(test_res)) {
      LR_uc   <- NA_real_; pval_uc <- NA_real_; pass_uc <- NA
      LR_ind  <- NA_real_; pval_ind <- NA_real_; pass_ind <- NA
      LR_cc   <- NA_real_; pval_cc  <- NA_real_; pass_cc  <- NA
    } else {
      LR_uc   <- if ("uc.LR"   %in% names(test_res)) as.numeric(test_res$uc.LR)   else NA_real_
      pval_uc <- if ("uc.LRp"  %in% names(test_res)) as.numeric(test_res$uc.LRp)  else NA_real_
      LR_ind  <- if ("ind.LR"  %in% names(test_res)) as.numeric(test_res$ind.LR)  else NA_real_
      pval_ind<- if ("ind.LRp" %in% names(test_res)) as.numeric(test_res$ind.LRp) else NA_real_
      LR_cc   <- if ("cc.LR"   %in% names(test_res)) as.numeric(test_res$cc.LR)   else NA_real_
      pval_cc <- if ("cc.LRp"  %in% names(test_res)) as.numeric(test_res$cc.LRp)  else NA_real_

      pass_uc  <- if (is.na(pval_uc))  NA else (pval_uc  > TEST_SIG_LEVEL)
      pass_ind <- if (is.na(pval_ind)) NA else (pval_ind > TEST_SIG_LEVEL)
      pass_cc  <- if (is.na(pval_cc))  NA else (pval_cc  > TEST_SIG_LEVEL)
    }

    results <- rbind(
      results,
      data.table(
        Model           = model_name,
        QuantileProb    = p,
        Tail            = tail_side,
        AlphaTail       = alpha_tail,
        HitRate         = hit_rate,
        Exceedances     = nexceed,
        N               = N_obs,
        Kupiec_LR       = LR_uc,
        Kupiec_pvalue   = pval_uc,
        Kupiec_Pass     = pass_uc,
        Indep_LR        = LR_ind,
        Indep_pvalue    = pval_ind,
        Indep_Pass      = pass_ind,
        CC_LR           = LR_cc,
        CC_pvalue       = pval_cc,
        CC_Pass         = pass_cc
      ),
      fill = TRUE
    )
  }
}


print(results)
