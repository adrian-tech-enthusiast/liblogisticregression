/*
  +----------------------------------------------------------------------+
  | Copyright 2026 Adrián Morelos                                        |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file objective.h
 * @brief What a fit makes small, the mean loss of the rows plus the penalty, and its derivatives.
 */

#ifndef OBJECTIVE_H
#define OBJECTIVE_H

#include "../include/logistic_regression.h"

/**
 * Calculate the mean loss of the rows plus the penalty.
 *
 * @param struct logistic_regression *model
 *   The model, of which this needs the settings and the room.
 * @param const struct logistic_regression_rows *rows
 *   Rows that logistic_regression_internal_check_rows() has passed.
 * @param const double *weights
 *   The weights.
 *
 * @return double
 *   The loss. It is infinite or NaN when a number on the way is too large.
 */
double logistic_regression_internal_calculate_loss(struct logistic_regression *model, const struct logistic_regression_rows *rows, const double *weights);

/**
 * Calculate the gradient and the Hessian of that loss. They and the squares of the means are in the
 * model then. Only the diagonal of the Hessian and what is above it are written.
 *
 * @param struct logistic_regression *model
 *   The model. Its weights are the place where the derivatives are taken.
 * @param const struct logistic_regression_rows *rows
 *   Rows that logistic_regression_internal_check_rows() has passed.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK, or LOGISTIC_REGRESSION_OUT_OF_RANGE when the gradient isn't finite. The
 *   Hessian may be too large all the same.
 */
enum logistic_regression_status logistic_regression_internal_calculate_derivatives(struct logistic_regression *model, const struct logistic_regression_rows *rows);

#endif // OBJECTIVE_H
