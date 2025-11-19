# --- Packages ---
#install.packages("fGarch")
library(data.table)
library(xts)
library(rugarch)
library(fGarch) 
library(dplyr)


INCLUDE_IV    <- TRUE
INCLUDE_IS    <- FALSE
INCLUDE_IK    <- TRUE
INCLUDE_SLOPE <- FALSE

# Automatically label version (same logic as Python)
VERSION <- dplyr::case_when(
  INCLUDE_IV & !INCLUDE_IS & !INCLUDE_IK & !INCLUDE_SLOPE ~ "IV",
  INCLUDE_IV & INCLUDE_IS & !INCLUDE_IK & !INCLUDE_SLOPE ~ "IV_IS",
  INCLUDE_IV & !INCLUDE_IS & INCLUDE_IK & !INCLUDE_SLOPE ~ "IV_IK",
  INCLUDE_IV & !INCLUDE_IS & !INCLUDE_IK & INCLUDE_SLOPE ~ "IV_Slope",
  INCLUDE_IV & INCLUDE_IS & INCLUDE_IK & !INCLUDE_SLOPE ~ "IV_IS_IK",
  INCLUDE_IV & INCLUDE_IS & !INCLUDE_IK & INCLUDE_SLOPE ~ "IV_IS_Slope",
  INCLUDE_IV & !INCLUDE_IS & INCLUDE_IK & INCLUDE_SLOPE ~ "IV_IK_Slope",
  INCLUDE_IV & INCLUDE_IS & INCLUDE_IK & INCLUDE_SLOPE ~ "IV_IS_IK_Slope",
  TRUE ~ "None"
)
cat(" Running version:", VERSION, "\n")


wti_path <- "data/WTI_cleaned.csv"
out_dir  <- "src/predictions"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)


# ==========================================
# 1) Load already-cleaned data from Python
# ==========================================
df <- fread(wti_path)  # cleaned using data_processing.py
df[, Date := as.IDate(Date)]
setorder(df, Date)

# The cleaned file already has:
#   IV, IS, IK, Slope  → predictors for next-day return
#   LogReturn          → next-day return (shifted backward)

# ------------------------------------------
# 2) Define features 
# ------------------------------------------

features <- c()
if (INCLUDE_IV)    features <- c(features, "IV")
if (INCLUDE_IS)    features <- c(features, "IS")
if (INCLUDE_IK)    features <- c(features, "IK")
if (INCLUDE_SLOPE) features <- c(features, "Slope")

# Subset dataframe and clean
df <- df[, c("Date", "LogReturn", features), with = FALSE]
df <- na.omit(df)

# convert to xts
r_xts <- xts(df$LogReturn, order.by = as.Date(df$Date)) # r_xts is daily return series, stored in format for rugarch
Xv <- as.matrix(df[, ..features]) # exogenous variables matrix
rownames(Xv) <- as.character(df$Date)

# ------------------------------------------
# 3) Train / test split 
# ------------------------------------------
#train_end_date <- as.Date("2013-12-31")  # same as TRAIN_VALIDATION_SPLIT
test_start_date <- as.Date("2014-12-31") # same as VALIDATION_TEST_SPLIT

#idx_train <- index(r_xts) <= train_end_date
idx_test  <- index(r_xts) >= test_start_date

# ------------------------------------------
# 4) EGARCH(1,1)-t with variance exogenous
# ------------------------------------------
spec <- ugarchspec(
  variance.model = list(
    model = "eGARCH",
    garchOrder = c(1,1),
    external.regressors = NULL
  ),
  mean.model = list(
    armaOrder = c(0,0),
    include.mean = FALSE,
    arfima = FALSE
  ),
  distribution.model = "sstd"
)

safe_fit <- function(spec, y, X) {
  spec_new <- ugarchspec(
    variance.model = list(
      model = "eGARCH",
      garchOrder = c(1,1),
      external.regressors = as.matrix(X)
    ),
    mean.model = list(
      armaOrder = c(0,0),
      include.mean = FALSE,
      arfima = FALSE
    ),
    distribution.model = "sstd"
  )
  fit <- try(ugarchfit(spec = spec_new, data = y, solver = "hybrid"), silent = TRUE)
  if (inherits(fit, "try-error")) return(NULL)
  fit
}


# ------------------------------------------
# 5) Rolling window out-of-sample forecasting
# ------------------------------------------
dates_test <- index(r_xts)[idx_test]
out_list <- vector("list", length(dates_test))

n_total <- length(dates_test)
pb <- txtProgressBar(min = 0, max = n_total, style = 3)  # style=3 → nice bar with %

for (i in seq_along(dates_test)) {
  test_date <- dates_test[i]

  window_size <- 2000
  fit_end_idx_all <- which(index(r_xts) < test_date)
  fit_end_idx <- tail(fit_end_idx_all, window_size)

  y_train <- r_xts[fit_end_idx]
  idx_match <- match(index(y_train), rownames(Xv))
  X_train <- Xv[idx_match, , drop = FALSE]

  # --- Rolling standardization (no leakage) ---
  mu_train <- colMeans(X_train, na.rm = TRUE)
  sd_train <- apply(X_train, 2, sd, na.rm = TRUE)
  sd_train[sd_train == 0] <- 1  # avoid divide-by-zero

  X_train_scaled <- sweep(X_train, 2, mu_train, "-")
  X_train_scaled <- sweep(X_train_scaled, 2, sd_train, "/")

  # --- Prepare exogenous test variable (scaled using same stats) ---
  X_next <- Xv[rownames(Xv) == as.character(test_date), , drop = FALSE]
  if (nrow(X_next) == 0) next

  X_next_scaled <- sweep(X_next, 2, mu_train, "-")
  X_next_scaled <- sweep(X_next_scaled, 2, sd_train, "/")

  # --- Fit EGARCH with scaled inputs ---
  fit <- safe_fit(spec, y_train, X_train_scaled)
  if (is.null(fit)) next

  # --- Print parameter summary for debugging ---
  if (i %% 50 == 0) {    # only print every 50th iteration to avoid spam
    cat("\n--- Model summary at step", i, "(", as.character(test_date), ") ---\n")
    show(fit)
  }

  fc <- ugarchforecast(
    fitORspec = fit,
    n.ahead = 1,
    external.forecasts = list(vregfor = X_next_scaled)
  )

  out_list[[i]] <- data.table(
    Date  = test_date,
    Mu    = 0.0,                       # <-- fixed zero-mean
    Sigma = as.numeric(sigma(fc)),
    Skew = coef(fit)["skew"],
    Nu    = coef(fit)["shape"]
  )
  setTxtProgressBar(pb, i)
}
close(pb) 

oos <- rbindlist(out_list, fill = TRUE)
truth <- data.table(Date = as.IDate(index(r_xts)), TrueY = as.numeric(r_xts)) # finding the realized returns associated with each date
oos <- merge(oos, truth, by = "Date", all.x = TRUE) # joins forecasted values with the actual realized returns

# ------------------------------------------
# 6) Compute VaR & ES 
# ------------------------------------------
# (same grid as Python)
quantiles <- c(
  0.002, 0.004, 0.005, 0.006, 0.008, 0.010, 0.015, 0.020, 0.025, 0.030,
  0.050, 0.165, 0.835, 0.950, 0.975, 0.990
)
es_levels <- c(0.01, 0.025, 0.05, 0.165, 0.835, 0.95, 0.975, 0.99)

# Vectorized quantile forecasts (same as EGARCH-t)
for (q in quantiles) {
  oos[[sprintf("Quantile_%0.3f", q)]] <-
    oos$Mu + oos$Sigma * qsstd(q, mean = 0, sd = 1,
                               nu = oos$Nu, xi = oos$Skew)
}



# --- Analytical Expected Shortfall for skewed Student-t ------------------

es_sstd <- function(mu, sigma, nu, skew, alpha) {
  integrand <- function(y) y * dsstd(y, mean = 0, sd = 1, nu = nu, xi = skew)

  if (alpha < 0.5) {
    q_alpha <- qsstd(alpha, mean = 0, sd = 1, nu = nu, xi = skew)
    tail_integral <- integrate(integrand, lower = -Inf, upper = q_alpha,
                               rel.tol = 1e-6, subdivisions = 2000)$value
    es_std <- tail_integral / alpha
  } else {
    q_alpha <- qsstd(alpha, mean = 0, sd = 1, nu = nu, xi = skew)
    tail_integral <- integrate(integrand, lower = q_alpha, upper = Inf,
                               rel.tol = 1e-6, subdivisions = 2000)$value
    es_std <- tail_integral / (1 - alpha)
  }

  ES <- mu + sigma * es_std
  return(ES)
}



# Using es_levels <- c(0.01, 0.025, 0.05, 0.165, 0.835, 0.95, 0.975, 0.99)

for (a in es_levels) {
  oos[[sprintf("ES_%0.3f", a)]] <- mapply(  # mapply returns a vector where each entry is that day's ES at level a
    es_sstd, oos$Mu, oos$Sigma, oos$Nu, oos$Skew,
    MoreArgs = list(alpha = a)
  )
}



# --- Arrange output and save ---
cols_front <- c("Date", "TrueY")
quantile_cols <- sprintf("Quantile_%0.3f", quantiles)
es_cols <- sprintf("ES_%0.3f", es_levels)
df_out <- oos[, c(cols_front, quantile_cols, es_cols), with = FALSE]

print(coef(fit)) # most recent good fit

out_path <- file.path(out_dir, sprintf("EGARCH_STANDARDIZED_%s.csv", VERSION))
fwrite(df_out, out_path)
cat("Saved:", out_path, "\n")