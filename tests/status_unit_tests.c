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
 * @file status_unit_tests.c
 * @brief The tests of the sentences for the statuses.
 */

#include <stddef.h>
#include <test.h>
#include "../include/logistic_regression_status_codes.h"
#include "status_unit_tests.h"

/**
 * A status and its sentence.
 */
struct status_test {

  /**
   * What it is, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The status.
   *
   * @var enum logistic_regression_status status.
   */
  enum logistic_regression_status status;

  /**
   * Its sentence.
   *
   * @var const char *expected.
   */
  const char *expected;
};

/**
 * Every status, and the numbers right before and behind them, which are none.
 */
static const struct status_test status_tests[] = {
  {"the sentence for LOGISTIC_REGRESSION_OK", LOGISTIC_REGRESSION_OK, "It worked."},
  {"the sentence for LOGISTIC_REGRESSION_BAD_ARGUMENT", LOGISTIC_REGRESSION_BAD_ARGUMENT, "The call is wrong: a pointer is NULL, a count is 0, the settings don't fit together, or a place for an answer shares memory with the rows."},
  {"the sentence for LOGISTIC_REGRESSION_NO_MEMORY", LOGISTIC_REGRESSION_NO_MEMORY, "There is not enough memory."},
  {"the sentence for LOGISTIC_REGRESSION_TOO_LARGE", LOGISTIC_REGRESSION_TOO_LARGE, "A count is too large: no array can have all the numbers of the model or of its rows."},
  {"the sentence for LOGISTIC_REGRESSION_NOT_FINITE", LOGISTIC_REGRESSION_NOT_FINITE, "An item or a weight is NaN or infinite."},
  {"the sentence for LOGISTIC_REGRESSION_BAD_LABEL", LOGISTIC_REGRESSION_BAD_LABEL, "A label is neither 0 nor 1."},
  {"the sentence for LOGISTIC_REGRESSION_NO_SINGLE_CHOICE", LOGISTIC_REGRESSION_NO_SINGLE_CHOICE, "A row of several items doesn't have exactly one label of 1."},
  {"the sentence for LOGISTIC_REGRESSION_NO_BEST_WEIGHTS", LOGISTIC_REGRESSION_NO_BEST_WEIGHTS, "The rows don't decide the weights. A penalty on every weight helps."},
  {"the sentence for LOGISTIC_REGRESSION_NO_LOWER_LOSS", LOGISTIC_REGRESSION_NO_LOWER_LOSS, "No part of a step lowers the loss."},
  {"the sentence for LOGISTIC_REGRESSION_NOT_SETTLED", LOGISTIC_REGRESSION_NOT_SETTLED, "The weights still moved after the last step that the settings allow."},
  {"the sentence for LOGISTIC_REGRESSION_OUT_OF_RANGE", LOGISTIC_REGRESSION_OUT_OF_RANGE, "The numbers grew too large for a double. Smaller items or a larger penalty help."},
  {"the sentence for LOGISTIC_REGRESSION_NO_WEIGHTS", LOGISTIC_REGRESSION_NO_WEIGHTS, "The model has no weights: nothing has fitted it or set them, or its last fit was refused."},
  {"the sentence for the number behind them", (enum logistic_regression_status)(LOGISTIC_REGRESSION_NO_WEIGHTS + 1), "This number is no status of liblogisticregression."},
  {"the sentence for the number before them", (enum logistic_regression_status)-1, "This number is no status of liblogisticregression."},
};

/** {@inheritdoc} */
size_t run_status_unit_tests(void) {
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(status_tests) / sizeof(status_tests[0]); i++) {
    const char *text = logistic_regression_status_text(status_tests[i].status);
    failure_count += unit_test_text(status_tests[i].name, text, status_tests[i].expected);
  }
  return failure_count;
}
