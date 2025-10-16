#' @title Sinkhorn Normalization
#'
#' @description
#' Iteratively normalizes a non-negative matrix so that all rows and columns
#' approximately sum to 1, implementing the Sinkhorn–Knopp algorithm.
#'
#' @param mat A non-negative square matrix.
#' @param tol Convergence tolerance for row and column sums. Default is 1e-4.
#' @param max_iter Maximum number of iterations. Default is 100.
#'
#' @details
#' The function alternately normalizes rows and columns until the matrix becomes
#' approximately doubly stochastic. It is used in MCSMOTE to transform Gaussian
#' distance-based weights into transition probabilities.
#'
#' @return A doubly stochastic matrix with rows and columns summing to 1.
#'
#' @author Fatih Saglam, saglamf89@gmail.com
#'
#' @examples
#' set.seed(1)
#' m <- matrix(runif(9), ncol = 3)
#' sinkhorn_normalize(m)
#'
#' @noRd

sinkhorn_normalize <- function(mat, tol = 1e-04, max_iter = 100) {
  for (i in 1:max_iter) {
    mat <- t(apply(mat, 1, function(m) m/sum(m)))
    mat <- t(apply(mat, 2, function(m) m/sum(m)))

    if (all(abs(rowSums(mat) - 1) < tol) && all(abs(colSums(mat) - 1) < tol)) {
      break
    }
  }
  return(mat)
}
