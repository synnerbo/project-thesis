# install.packages("esback")  # if needed
library(esback)
library(dplyr)
library(tidyr)
library(readr)
library(stringr)
library(knitr)
library(kableExtra)

# ----------------- CONFIG -----------------
csv_path <- "src/predictions/lgbm_predictions_IV_IS_IK_Slope_full_wti_hyperpar2.csv"

# Choose the alphas you want in the table (must match available columns)
alphas <- c(0.010, 0.025, 0.050, 0.165, 0.835, 0.950, 0.975, 0.990)

# ESR settings (same as in your other script)
esr_version <- 1
sig_level   <- 0.05
cov_cfg <- list(sparsity = "nid", sigma_est = "scl_sp", misspec = TRUE)

# Column-name helpers (3 decimals, like "0.010")
q_col  <- function(a) sprintf("Quantile_%0.3f", a)
es_col <- function(a) sprintf("ES_%0.3f", a)

# ----------------- READ + CLEAN -----------------
df <- read_csv(csv_path, show_col_types = FALSE) %>%
  # make sure numerics are numeric (protect against factors/characters)
  mutate(
    across(matches("^Quantile_"), as.numeric),
    across(matches("^ES_"), as.numeric),
    TrueY = as.numeric(TrueY)
  ) %>%
  arrange(Date)

# If your Date is character but you don't need joins, no need to convert to Date class


# ----------------- RUN ESR PER ALPHA -----------------
run_one_alpha <- function(a) {
  qc <- q_col(a)
  ec <- es_col(a)
  if (!(qc %in% names(df))) stop("Missing column: ", qc)
  if (!(ec %in% names(df))) stop("Missing column: ", ec)

  sub <- df %>%
    select(Date, TrueY, !!qc, !!ec) %>%
    filter(is.finite(TrueY), is.finite(.data[[qc]]), is.finite(.data[[ec]]))

  if (nrow(sub) < 30) {
    return(tibble(alpha = a, n = nrow(sub), p_value = NA_real_, pass = NA))
  }

  # Map right-tail (a > 0.5) to left-tail by sign flip and alpha -> 1-a
  if (a > 0.5) {
    r_use <- -sub$TrueY
    q_use <- -sub[[qc]]
    e_use <- -sub[[ec]]
    a_use <- 1 - a
  } else {
    r_use <-  sub$TrueY
    q_use <-  sub[[qc]]
    e_use <-  sub[[ec]]
    a_use <- a
  }

  res <- tryCatch(
    esr_backtest(
      r = r_use,
      q = q_use,
      e = e_use,
      alpha = a_use,
      version = esr_version,
      cov_config = cov_cfg
    ),
    error = function(e) NULL
  )

  pval <- if (is.null(res)) NA_real_ else res$pvalue_twosided_asymptotic
  tibble(alpha = a, n = nrow(sub), p_value = pval, pass = !is.na(pval) & pval >= sig_level)
}






results_long <- bind_rows(lapply(alphas, run_one_alpha)) %>%
  mutate(alpha_lab = scales::percent(alpha, accuracy = 0.1))

# Pretty long table
cat("\n# ESR strict backtest (version", esr_version, "), sig =", sig_level, "\n")
print(kable(results_long %>%
        transmute(Alpha = alpha_lab, N = n, `p-value` = round(p_value, 3),
                  Result = ifelse(is.na(p_value), "—", ifelse(pass, "PASS", "FAIL"))),
      format = "pipe", align = "c") %>% kable_styling())

# Wide “paper-like” table with just p-values
results_wide <- results_long %>%
  select(alpha_lab, p_value) %>%
  pivot_wider(names_from = alpha_lab, values_from = p_value) %>%
  mutate(across(everything(), ~ ifelse(is.na(.x), NA, round(.x, 3))))

cat("\n# ESR p-values (wide)\n")
print(kable(results_wide, format = "pipe", align = "c"))

# If you want a LaTeX table:
# print(kable(results_wide, "latex", booktabs = TRUE, digits = 3))
