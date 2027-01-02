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
 * @file status_codes.c
 * @brief A sentence for each answer.
 */

#include "../include/logistic_regression_status_codes.h"

/** {@inheritdoc} */
const char* logistic_regression_status_text(enum logistic_regression_status status) {
  switch (status) {
    case LOGISTIC_REGRESSION_OK:
      return "It worked.";
    case LOGISTIC_REGRESSION_BAD_ARGUMENT:
      return "The call is wrong: a pointer is NULL, a count is 0, the settings don't fit together, or a place for an answer shares memory with the rows.";
    case LOGISTIC_REGRESSION_NO_MEMORY:
      return "There is not enough memory.";
    case LOGISTIC_REGRESSION_TOO_LARGE:
      return "A count is too large: no array can have all the numbers of the model or of its rows.";
    case LOGISTIC_REGRESSION_NOT_FINITE:
      return "An item or a weight is NaN or infinite.";
    case LOGISTIC_REGRESSION_BAD_LABEL:
      return "A label is neither 0 nor 1.";
    case LOGISTIC_REGRESSION_NO_SINGLE_CHOICE:
      return "A row of several items doesn't have exactly one label of 1.";
    case LOGISTIC_REGRESSION_NO_BEST_WEIGHTS:
      return "The rows don't decide the weights. A penalty on every weight helps.";
    case LOGISTIC_REGRESSION_NO_LOWER_LOSS:
      return "No part of a step lowers the loss.";
    case LOGISTIC_REGRESSION_NOT_SETTLED:
      return "The weights still moved after the last step that the settings allow.";
    case LOGISTIC_REGRESSION_OUT_OF_RANGE:
      return "The numbers grew too large for a double. Smaller items or a larger penalty help.";
    case LOGISTIC_REGRESSION_NO_WEIGHTS:
      return "The model has no weights: nothing has fitted it or set them, or its last fit was refused.";
    default:
      return "This number is no status of liblogisticregression.";
  }
}
