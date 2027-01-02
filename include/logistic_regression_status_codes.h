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
 * @file logistic_regression_status_codes.h
 * @brief Everything that a logistic regression can answer, and a sentence for each answer.
 */

#ifndef LOGISTIC_REGRESSION_STATUS_CODES_H
#define LOGISTIC_REGRESSION_STATUS_CODES_H

/**
 * How a call ended.
 */
enum logistic_regression_status {

  /**
   * It worked.
   */
  LOGISTIC_REGRESSION_OK = 0,

  /**
   * The call is wrong: a pointer is NULL, a count is 0, the settings don't fit together, or a
   * place for an answer shares memory with the rows.
   */
  LOGISTIC_REGRESSION_BAD_ARGUMENT = 1,

  /**
   * There is not enough memory.
   */
  LOGISTIC_REGRESSION_NO_MEMORY = 2,

  /**
   * The model or its rows would need a larger array than there can be: it has PTRDIFF_MAX bytes at
   * most. A count that went below 0 is one of these.
   */
  LOGISTIC_REGRESSION_TOO_LARGE = 3,

  /**
   * An item or a weight that the program gave is NaN or infinite.
   */
  LOGISTIC_REGRESSION_NOT_FINITE = 4,

  /**
   * A label is neither 0 nor 1.
   */
  LOGISTIC_REGRESSION_BAD_LABEL = 5,

  /**
   * A row of several items doesn't have exactly one label of 1.
   */
  LOGISTIC_REGRESSION_NO_SINGLE_CHOICE = 6,

  /**
   * The rows don't decide the weights: other ones are as good, or ever larger ones are better. A
   * penalty on every weight helps.
   */
  LOGISTIC_REGRESSION_NO_BEST_WEIGHTS = 7,

  /**
   * No part of a step lowers the loss.
   */
  LOGISTIC_REGRESSION_NO_LOWER_LOSS = 8,

  /**
   * The weights still moved after the last step that the settings allow.
   */
  LOGISTIC_REGRESSION_NOT_SETTLED = 9,

  /**
   * The numbers grew too large for a double. Smaller items or a larger penalty help.
   */
  LOGISTIC_REGRESSION_OUT_OF_RANGE = 10,

  /**
   * The model has no weights: nothing has fitted it or set them, or its last fit was refused.
   */
  LOGISTIC_REGRESSION_NO_WEIGHTS = 11,
};

/**
 * Give the sentence for a status, for a message of the program.
 *
 * @param enum logistic_regression_status status
 *   The status.
 *
 * @return const char*
 *   The sentence, which is never NULL. A number that is no status has one too.
 */
const char* logistic_regression_status_text(enum logistic_regression_status status);

#endif // LOGISTIC_REGRESSION_STATUS_CODES_H
