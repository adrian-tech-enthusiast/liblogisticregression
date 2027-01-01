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
 * @file rows.h
 * @brief Tell whether a model can learn from the rows of a program.
 */

#ifndef ROWS_H
#define ROWS_H

#include <stddef.h>
#include "../include/logistic_regression.h"

/**
 * Look at the rows, at each label and at each number, before anything is calculated.
 *
 * @param const struct logistic_regression *model
 *   The model.
 * @param const struct logistic_regression_rows *rows
 *   The rows.
 * @param size_t *wrong_row_out
 *   Receives the first wrong row, or SIZE_MAX when no row is wrong.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK, LOGISTIC_REGRESSION_BAD_ARGUMENT, LOGISTIC_REGRESSION_TOO_LARGE, or
 *   what is wrong with a row: LOGISTIC_REGRESSION_BAD_LABEL, LOGISTIC_REGRESSION_NO_SINGLE_CHOICE,
 *   or LOGISTIC_REGRESSION_NOT_FINITE.
 */
enum logistic_regression_status logistic_regression_internal_check_rows(const struct logistic_regression *model, const struct logistic_regression_rows *rows, size_t *wrong_row_out);

#endif // ROWS_H
