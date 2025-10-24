# --- Setup & libraries -------------------------------------------------
# install.packages("data.table")  # Uncomment if needed
# install.packages("esreg")
# install.packages("pbapply")
# install.packages("parallel")

library(data.table)

# --- Load dataset ------------------------------------------------------
wti_path <- "data/processed/wti_cleaned.csv"
D <- fread(wti_path)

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
include_SLOPE  <- FALSE   # Toggle this to TRUE if you want Slope included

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

  t_forecast_QES_DB <- function(y, x, alpha) {
    if (!("matrix" %in% class(x))) x <- as.matrix(x)
    chng <- FALSE
    if (alpha > 0.5) { y <- -y; x <- -x; alpha <- 1 - alpha; chng <- TRUE }
    win <- length(y) - 1
    fit <- esreg::esreg(y[1:win] ~ x[1:win, ], alpha = alpha)
    q <- c(1, x[length(y), ]) %*% fit$coefficients_q
    e <- c(1, x[length(y), ]) %*% fit$coefficients_e
    out <- data.frame(y = y[length(y)], q = q, e = e)
    if (chng) out <- -out
    out
  }

  t_roll_QES_DB <- function(y, x, dates, alpha, windowSize = WINDOW_SIZE, nc = 8) {
    df <- data.frame(date = dates, y = y, x)
    cl <- makePSOCKcluster(nc)
    on.exit(stopCluster(cl), add = TRUE)
    clusterExport(cl, c("t_forecast_QES_DB", "df", "alpha", "windowSize"), envir = environment())
    res <- rbindlist(pblapply((windowSize + 1):nrow(df), function(i) {
      yy <- df[(i - windowSize):i, 2]
      xx <- df[(i - windowSize):i, -(1:2)]
      t_forecast_QES_DB(y = yy, x = xx, alpha = alpha)
    }, cl = cl))
    cbind(date = df$date[(windowSize + 1):nrow(df)], res)
  }

  # Extract relevant columns dynamically
  y <- dt$LogReturn
  x <- as.matrix(dt[, ..feature_list])
  dates <- dt$Date

  for (es in ES) {
    cat("Running ES level:", es, "\n")
    tmp <- t_roll_QES_DB(y, x, dates, alpha = es, windowSize = EW, nc = nc)
    dt[Date %in% tmp$date, paste0("DB_", es) := tmp$q]
    dt[Date %in% tmp$date, paste0("DB_ES_", es) := tmp$e]

    # --- Sanity checks ------------------------------------------------
    var_col <- paste0("DB_", es)
    es_col  <- paste0("DB_ES_", es)

    # Left tail (α < 0.5): VaR negative, ES ≤ VaR
    if (es < 0.5) {
      dt[get(var_col) > 0, (var_col) := -1e-4]
      dt[get(es_col) > get(var_col),
         c(var_col, es_col) := .(shift(get(var_col), 1L, type = "lag"),
                                 shift(get(es_col), 1L, type = "lag"))]
    }

    # Right tail (α > 0.5): VaR positive, ES ≥ VaR
    if (es > 0.5) {
      dt[get(var_col) < 0, (var_col) := 1e-4]
      dt[get(es_col) < get(var_col),
         c(var_col, es_col) := .(shift(get(var_col), 1L, type = "lag"),
                                 shift(get(es_col), 1L, type = "lag"))]
    }

  }
  
  return(dt)
}



# --- Run model ---------------------------------------------------------
results <- DB_WTI(D, feature_list = feature_list)

# --- Save results dynamically -----------------------------------------
output_file <- paste0("DB_", version, "_WTI_2.csv")
fwrite(results, output_file)

cat("✅ Finished! Saved results to:", normalizePath(output_file), "\n")
