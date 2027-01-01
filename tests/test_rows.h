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
 * @file test_rows.h
 * @brief What several groups of tests share: settings, random rows, and a fit with a model of its
 * own.
 */

#ifndef TEST_ROWS_H
#define TEST_ROWS_H

#include <stddef.h>
#include <stdint.h>
#include "../include/logistic_regression.h"

/**
 * The most weights that a model of a test has.
 */
#define MOST_WEIGHTS 20

/**
 * The most items that all rows of a test have together.
 */
#define MOST_ITEMS 200

/**
 * Room for the rows of a test.
 */
struct test_rows {

  /**
   * The items, one after the other.
   *
   * @var double items[MOST_ITEMS * MOST_WEIGHTS].
   */
  double items[MOST_ITEMS * MOST_WEIGHTS];

  /**
   * The label of each item.
   *
   * @var double labels[MOST_ITEMS].
   */
  double labels[MOST_ITEMS];
};

/**
 * Make settings with the usual limits. All weights have the penalty, or none of them has one.
 *
 * @param enum logistic_regression_kind kind
 *   What a row is.
 * @param size_t weight_count
 *   How many weights the model has.
 * @param size_t items_per_row
 *   How many items a row has.
 * @param double penalty
 *   The penalty, or 0 for none.
 *
 * @return struct logistic_regression_settings
 *   The settings.
 */
struct logistic_regression_settings make_settings(enum logistic_regression_kind kind, size_t weight_count, size_t items_per_row, double penalty);

/**
 * Write random rows: numbers between -2 and 2, and labels that don't depend on them.
 *
 * @param const struct logistic_regression_settings *settings
 *   The settings of the model.
 * @param uint64_t seed
 *   Where the generator starts.
 * @param size_t row_count
 *   How many rows there are. All their items fit into the room.
 * @param struct test_rows *room
 *   Receives the rows.
 *
 * @return struct logistic_regression_rows
 *   The same rows, as the library takes them. They point into the room.
 */
struct logistic_regression_rows write_random_rows(const struct logistic_regression_settings *settings, uint64_t seed, size_t row_count, struct test_rows *room);

/**
 * Fit a new model, and destroy it.
 *
 * @param const struct logistic_regression_settings *settings
 *   The settings.
 * @param const struct logistic_regression_rows *rows
 *   The rows.
 * @param double *weights_out
 *   Receives the weights, or NaN for each one.
 * @param struct logistic_regression_report *report_out
 *   Receives the report.
 *
 * @return enum logistic_regression_status
 *   What the fit said, or why there was no model.
 */
enum logistic_regression_status fit_new_model(const struct logistic_regression_settings *settings, const struct logistic_regression_rows *rows, double *weights_out, struct logistic_regression_report *report_out);

/**
 * Count the numbers that aren't NaN.
 *
 * @param const double *values
 *   The numbers.
 * @param size_t count
 *   How many there are.
 *
 * @return size_t
 *   How many of them aren't NaN.
 */
size_t count_numbers(const double *values, size_t count);

#endif // TEST_ROWS_H
