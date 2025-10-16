#' @title  Monte Carlo SMOTE (MCSMOTE)
#'
#' @description Resampling with MCSMOTE
#'
#' @param x feature matrix.
#' @param y a factor class variable with two classes.
#' @param thresh_qntl A quantile threshold (between 0 and 1) that controls the
#' sensitivity of the Gaussian kernel to pairwise distances among minority
#' samples. Smaller values make the kernel more selective by shrinking the
#' effective neighborhood radius (emphasizing closer neighbors), while larger
#' values allow broader smoothing across samples. Default is 0.1.
#' @param ovRate Oversampling rate multiplied by the difference between maximum
#' and other of class sizes. Default is 1 meaning full balance.
#' @param ... not used.
#'
#' @details
#' #' MCSMOTE (Sağlam and Cengiz, 2025) enhances classical SMOTE by introducing a
#' stochastic transition matrix derived from Gaussian kernel–based distance
#' weighting among minority samples. The method probabilistically selects
#' neighbor pairs according to this matrix and generates synthetic instances
#' through Monte Carlo sampling along adaptive interpolation paths. This
#' approach reduces oversampling bias, preserves local data structure, and
#' improves robustness against noisy and borderline samples.
#'
#' Note: Only for binary classification for now.
#'
#' @return a list with resampled dataset.
#'  \item{x_new}{Resampled feature matrix.}
#'  \item{y_new}{Resampled target variable.}
#'  \item{x_syn}{Generated synthetic feature data.}
#'  \item{y_syn}{Generated synthetic label data.}
#'
#' @author Fatih Saglam, saglamf89@gmail.com
#'
#' @importFrom  Rfast Dist
#' @importFrom  RANN nn2
#' @importFrom  stats runif
#' @importFrom  stats sd
#' @importFrom  stats quantile
#'
#' @references
#' Sağlam, F., & Cengiz, M. A. (2025). MCSMOTE: A transition matrix-driven
#' oversampling technique for class imbalance. Applied Soft Computing, 113906.
#'
#' @examples
#'
#' set.seed(1)
#' x <- rbind(matrix(rnorm(2000, 3, 1), ncol = 2, nrow = 1000),
#'            matrix(rnorm(100, 5, 1), ncol = 2, nrow = 50))
#' y <- as.factor(c(rep("negative", 1000), rep("positive", 50)))
#'
#' plot(x, col = y)
#'
#' # resampling
#' m <- MCSMOTE(x = x, y = y, k = 7)
#'
#' plot(m$x_new, col = m$y_new)
#'
#' @rdname MCSMOTE
#' @export

MCSMOTE <- function(
    x,
    y,
    thresh_qntl = 0.1,
    ovRate = 1,
    ...) {

  p <- ncol(x)
  n <- nrow(x)

  gaussian_kernel <- function(dist_mat, thresh_qntl = 0.1) {
    qntl <- apply(dist_mat, 2, function(m) quantile(m, thresh_qntl))
    sapply(1:ncol(dist_mat), function(m) {
      exp(-dist_mat[, m]^2/(2 * qntl[m]^2))
    })
  }

  var_names <- colnames(x)
  x <- as.matrix(x)

  class_names <- levels(y)
  class_pos <- names(which.min(table(y)))
  class_neg <- class_names[class_names != class_pos]

  x_pos <- x[y == class_pos, , drop = FALSE]
  x_neg <- x[y == class_neg, , drop = FALSE]

  n_pos <- nrow(x_pos)
  n_neg <- nrow(x_neg)

  dist_pos2pos <- Dist(x_pos)
  weights_pos2pos <- gaussian_kernel(dist_pos2pos, thresh_qntl)
  weights_pos2pos_normalized <- sinkhorn_normalize(weights_pos2pos)

  i_nn_pos2pos <- RANN::nn2(data = x_pos, query = x_pos, k = 2)$nn.idx[, -1, drop = FALSE]
  n_needed <- round((n_neg - n_pos) * ovRate)
  x_syn <- matrix(data = NA, nrow = 0, ncol = p)

  repeat {
    if (nrow(x_syn) >= n_needed) {
      break
    }
    i_selected <- sample((1:n_pos), size = 1)

    i_center <- i_nn_pos2pos[i_selected, ]
    i_target <- sample((1:n_pos), size = 1, prob = (weights_pos2pos_normalized[i_center, ]))
    r <- runif(1)
    x_syn_step <- x_pos[i_center, ] - r * (x_pos[i_center, ] - x_pos[i_target, ])
    x_syn <- rbind(x_syn, x_syn_step)
  }

  y_syn <- factor(rep(class_pos, n_needed), levels = class_names, labels = class_names)

  x_new <- rbind(x, x_syn)
  y_new <- c(y, y_syn)

  rownames(x_new) <- NULL
  colnames(x_new) <- var_names

  return(list(
    x_new = x_new,
    y_new = y_new,
    x_syn = x_syn,
    y_syn = y_syn
  ))
}
