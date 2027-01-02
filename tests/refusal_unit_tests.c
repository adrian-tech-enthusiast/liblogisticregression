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
 * @file refusal_unit_tests.c
 * @brief The tests of what each function refuses, and of what it leaves behind then.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <num.h>
#include <test.h>
#include "../include/logistic_regression.h"
#include "refusal_unit_tests.h"
#include "test_rows.h"

/**
 * How many weights the models of these tests have.
 */
#define WEIGHT_COUNT 3

/**
 * How many rows the tables have.
 */
#define ROW_COUNT 10

/**
 * How many items a row with a choice has.
 */
#define ITEMS_PER_ROW 4

/**
 * Settings, and what the library says about them.
 */
struct settings_test {

  /**
   * What they are, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The settings.
   *
   * @var struct logistic_regression_settings settings.
   */
  struct logistic_regression_settings settings;

  /**
   * The answer.
   *
   * @var enum logistic_regression_status expected.
   */
  enum logistic_regression_status expected;
};

/**
 * Settings that differ from right ones in one field. The right ones are a yes or no with 3 weights,
 * a first one without the penalty of 0.1, 50 steps, and the tolerance 1e-10.
 */
static const struct settings_test settings_tests[] = {
  {"right settings", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 1, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_OK},
  {"no penalty for any weight", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 3, 0.0, 50, 1e-10}, LOGISTIC_REGRESSION_OK},
  {"a choice of four", {LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 3, 4, 0, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_OK},
  {"a choice of one", {LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 3, 1, 0, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_OK},
  {"settings that are all 0", {0}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"a forgotten kind", {.kind = (enum logistic_regression_kind)0, .weight_count = 3, .items_per_row = 1, .unpenalized_count = 1, .penalty = 0.1, .step_limit = 50, .tolerance = 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"a kind that isn't there", {(enum logistic_regression_kind)3, 3, 1, 1, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"no weight", {LOGISTIC_REGRESSION_YES_OR_NO, 0, 1, 0, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"no weight and no penalty", {LOGISTIC_REGRESSION_YES_OR_NO, 0, 1, 0, 0.0, 50, 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"no item in a yes or no", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 0, 1, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"no item in a choice", {LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 3, 0, 1, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"two items in a yes or no", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 2, 1, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"more weights without a penalty than weights", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 4, 0.0, 50, 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"more weights without a penalty than weights, and a penalty", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 4, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"a forgotten penalty", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 1, 0.0, 50, 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"a penalty that no weight gets", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 3, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"a penalty below 0", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 1, -0.1, 50, 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"a penalty that is NaN", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 1, NAN, 50, 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"an infinite penalty", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 1, INFINITY, 50, 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"no step", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 1, 0.1, 0, 1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"a tolerance of 0", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 1, 0.1, 50, 0.0}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"a tolerance below 0", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 1, 0.1, 50, -1e-10}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"a tolerance that is NaN", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 1, 0.1, 50, NAN}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"an infinite tolerance", {LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 1, 0.1, 50, INFINITY}, LOGISTIC_REGRESSION_BAD_ARGUMENT},
  {"a Hessian whose number of places doesn't fit into a size", {LOGISTIC_REGRESSION_YES_OR_NO, SIZE_MAX / 2, 1, 1, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_TOO_LARGE},
  {"a number of weights that went below 0", {LOGISTIC_REGRESSION_YES_OR_NO, (size_t)(3 - 4), 1, 1, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_TOO_LARGE},
  {"a number of items that went below 0", {LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 3, (size_t)(3 - 4), 1, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_TOO_LARGE},
  {"a Hessian with more bytes than an array can have", {LOGISTIC_REGRESSION_YES_OR_NO, (size_t)1 << 30, 1, 1, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_TOO_LARGE},
  {"a row with more bytes than an array can have", {LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 3, (size_t)PTRDIFF_MAX / 16, 1, 0.1, 50, 1e-10}, LOGISTIC_REGRESSION_TOO_LARGE},
};

/**
 * Create a model that is there before a call, so that a place which the call has to set doesn't
 * begin with NULL.
 *
 * @return struct logistic_regression*
 *   The model, or NULL when the creation failed.
 */
static struct logistic_regression* create_other_model(void) {
  const struct logistic_regression_settings settings = make_settings(LOGISTIC_REGRESSION_YES_OR_NO, WEIGHT_COUNT, 1, 0.1);
  struct logistic_regression *model = NULL;
  enum logistic_regression_status status = logistic_regression_create(&settings, &model);
  return (status == LOGISTIC_REGRESSION_OK) ? model : NULL;
}

/**
 * Check the answer about some settings, and that only right ones give a model.
 *
 * @param const struct settings_test *test
 *   The settings and the answer.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_settings(const struct settings_test *test) {
  struct logistic_regression *other = create_other_model();
  struct logistic_regression *model = other;
  enum logistic_regression_status checked = logistic_regression_check_settings(&test->settings);
  enum logistic_regression_status created = logistic_regression_create(&test->settings, &model);
  bool has_model = (model != NULL);
  bool is_right = (other != NULL && model != other);
  is_right = is_right && checked == test->expected && created == test->expected;
  if (model != other) {
    logistic_regression_destroy(&model);
  }
  logistic_regression_destroy(&other);
  return unit_test_report(test->name, "have the right answer", is_right && has_model == (test->expected == LOGISTIC_REGRESSION_OK));
}

/**
 * Check the calls of the two functions for settings with NULL.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_missing_settings(void) {
  const struct logistic_regression_settings settings = make_settings(LOGISTIC_REGRESSION_YES_OR_NO, WEIGHT_COUNT, 1, 0.1);
  enum logistic_regression_status checked = logistic_regression_check_settings(NULL);
  size_t failure_count = unit_test_report("logistic_regression_check_settings()", "refuses NULL", checked == LOGISTIC_REGRESSION_BAD_ARGUMENT);
  struct logistic_regression *other = create_other_model();
  struct logistic_regression *model = other;
  enum logistic_regression_status created = logistic_regression_create(NULL, &model);
  bool is_empty = (other != NULL && model == NULL);
  failure_count += unit_test_report("logistic_regression_create()", "refuses settings that are NULL", created == LOGISTIC_REGRESSION_BAD_ARGUMENT && is_empty);
  logistic_regression_destroy(&other);
  created = logistic_regression_create(&settings, NULL);
  return failure_count + unit_test_report("logistic_regression_create()", "refuses a place that is NULL", created == LOGISTIC_REGRESSION_BAD_ARGUMENT);
}

/**
 * Wrong rows, and what the library says about them.
 */
struct rows_test {

  /**
   * What is wrong, for the lines of the checks.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * What a row is.
   *
   * @var enum logistic_regression_kind kind.
   */
  enum logistic_regression_kind kind;

  /**
   * The number that stands in the place of an item, or 0 to leave all of them.
   *
   * @var double item.
   */
  double item;

  /**
   * Its place among all numbers.
   *
   * @var size_t item_place.
   */
  size_t item_place;

  /**
   * The number that stands in the place of a label.
   *
   * @var double label.
   */
  double label;

  /**
   * Its place among all labels, or SIZE_MAX to leave all of them.
   *
   * @var size_t label_place.
   */
  size_t label_place;

  /**
   * The answer.
   *
   * @var enum logistic_regression_status expected.
   */
  enum logistic_regression_status expected;

  /**
   * The row that the report names.
   *
   * @var size_t wrong_row.
   */
  size_t wrong_row;
};

/**
 * Tables with a wrong number. The right ones have 10 rows of 1 or 4 items with 3 numbers, and the
 * choice is always the first item.
 */
static const struct rows_test rows_tests[] = {
  {"a number that is NaN", LOGISTIC_REGRESSION_YES_OR_NO, NAN, 7, 0.0, SIZE_MAX, LOGISTIC_REGRESSION_NOT_FINITE, 2},
  {"a last number that is infinite", LOGISTIC_REGRESSION_YES_OR_NO, INFINITY, 29, 0.0, SIZE_MAX, LOGISTIC_REGRESSION_NOT_FINITE, 9},
  {"a number of a choice that is infinite", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, -INFINITY, 47, 0.0, SIZE_MAX, LOGISTIC_REGRESSION_NOT_FINITE, 3},
  {"a label of 0.5", LOGISTIC_REGRESSION_YES_OR_NO, 0.0, 0, 0.5, 4, LOGISTIC_REGRESSION_BAD_LABEL, 4},
  {"a label of -1", LOGISTIC_REGRESSION_YES_OR_NO, 0.0, 0, -1.0, 0, LOGISTIC_REGRESSION_BAD_LABEL, 0},
  {"a last label that is NaN", LOGISTIC_REGRESSION_YES_OR_NO, 0.0, 0, NAN, 9, LOGISTIC_REGRESSION_BAD_LABEL, 9},
  {"a label of 2 in a choice", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 0.0, 0, 2.0, 21, LOGISTIC_REGRESSION_BAD_LABEL, 5},
  {"a choice of two items", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 0.0, 0, 1.0, 27, LOGISTIC_REGRESSION_NO_SINGLE_CHOICE, 6},
  {"a choice of no item", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 0.0, 0, 0.0, 36, LOGISTIC_REGRESSION_NO_SINGLE_CHOICE, 9},
  {"a wrong label before a wrong number", LOGISTIC_REGRESSION_YES_OR_NO, NAN, 24, 3.0, 5, LOGISTIC_REGRESSION_BAD_LABEL, 5},
  {"a wrong number before a wrong label", LOGISTIC_REGRESSION_YES_OR_NO, NAN, 12, 3.0, 5, LOGISTIC_REGRESSION_NOT_FINITE, 4},
};

/**
 * Tell whether a report has anything of a fit.
 *
 * @param const struct logistic_regression_report *report
 *   The report.
 *
 * @return bool
 *   False when no step was taken, and the loss and the move are NaN.
 */
static bool has_report_numbers(const struct logistic_regression_report *report) {
  return report->step_count != 0 || !isnan(report->loss) || !isnan(report->largest_move);
}

/**
 * Check that the three functions which take rows refuse them, and what they leave.
 *
 * @param struct logistic_regression *model
 *   A model that has weights. It has none afterwards.
 * @param const struct logistic_regression_rows *rows
 *   The rows, or NULL.
 * @param enum logistic_regression_status expected
 *   The answer.
 * @param size_t wrong_row
 *   The row that the report names.
 *
 * @return bool
 *   True when all is right.
 */
static bool are_refused(struct logistic_regression *model, const struct logistic_regression_rows *rows, enum logistic_regression_status expected, size_t wrong_row) {
  double loss = 7.0;
  double gradient[WEIGHT_COUNT] = {7.0, 7.0, 7.0};
  double weights[WEIGHT_COUNT] = {7.0, 7.0, 7.0};
  struct logistic_regression_report report = {.step_count = 7, .loss = 7.0, .largest_move = 7.0, .wrong_row = 7};
  enum logistic_regression_status lost = logistic_regression_calculate_loss(model, rows, &loss);
  enum logistic_regression_status derived = logistic_regression_calculate_gradient(model, rows, gradient);
  enum logistic_regression_status kept = logistic_regression_copy_weights(model, weights);
  bool is_right = (lost == expected && derived == expected && kept == LOGISTIC_REGRESSION_OK);
  is_right = is_right && isnan(loss) && count_numbers(gradient, WEIGHT_COUNT) == 0;

  enum logistic_regression_status fitted = logistic_regression_fit(model, rows, &report);
  enum logistic_regression_status copied = logistic_regression_copy_weights(model, weights);
  is_right = is_right && fitted == expected && copied == LOGISTIC_REGRESSION_NO_WEIGHTS;
  is_right = is_right && count_numbers(weights, WEIGHT_COUNT) == 0;
  bool has_numbers = has_report_numbers(&report);
  return is_right && !has_numbers && report.wrong_row == wrong_row;
}

/**
 * Make a model, and the right rows that the wrong ones begin with.
 *
 * @param enum logistic_regression_kind kind
 *   What a row is.
 * @param struct test_rows *room
 *   Receives the rows.
 * @param struct logistic_regression_rows *rows_out
 *   Receives the same rows, as the library takes them.
 *
 * @return struct logistic_regression*
 *   A model that was fitted to them, or NULL when a call failed.
 */
static struct logistic_regression* create_fitted(enum logistic_regression_kind kind, struct test_rows *room, struct logistic_regression_rows *rows_out) {
  size_t items_per_row = (kind == LOGISTIC_REGRESSION_ONE_OF_SEVERAL) ? ITEMS_PER_ROW : 1;
  const struct logistic_regression_settings settings = make_settings(kind, WEIGHT_COUNT, items_per_row, 0.1);
  *rows_out = write_random_rows(&settings, 51, ROW_COUNT, room);
  for (size_t i = 0; kind == LOGISTIC_REGRESSION_ONE_OF_SEVERAL && i < ROW_COUNT * ITEMS_PER_ROW; i++) {
    room->labels[i] = (i % ITEMS_PER_ROW == 0) ? 1.0 : 0.0;
  }
  struct logistic_regression *model = NULL;
  enum logistic_regression_status created = logistic_regression_create(&settings, &model);
  enum logistic_regression_status fitted = logistic_regression_fit(model, rows_out, NULL);
  if (created != LOGISTIC_REGRESSION_OK || fitted != LOGISTIC_REGRESSION_OK) {
    logistic_regression_destroy(&model);
  }
  return model;
}

/**
 * Check a table with a wrong number.
 *
 * @param const struct rows_test *test
 *   The wrong number and the answer.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_rows(const struct rows_test *test) {
  struct test_rows room;
  struct logistic_regression_rows rows;
  struct logistic_regression *model = create_fitted(test->kind, &room, &rows);
  if (test->item != 0.0) {
    room.items[test->item_place] = test->item;
  }
  if (test->label_place != SIZE_MAX) {
    room.labels[test->label_place] = test->label;
  }
  bool is_right = (model != NULL && are_refused(model, &rows, test->expected, test->wrong_row));
  logistic_regression_destroy(&model);
  return unit_test_report(test->name, "is refused", is_right);
}

/**
 * Check rows that aren't there, a number of rows that went below 0, and one whose product with the
 * weights wraps around and looks small.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_missing_rows(void) {
  struct test_rows room;
  struct logistic_regression_rows rows;
  struct logistic_regression *model = create_fitted(LOGISTIC_REGRESSION_YES_OR_NO, &room, &rows);
  const double weights[WEIGHT_COUNT] = {1.0, 2.0, 3.0};
  const struct logistic_regression_rows wrong_rows[] = {
    {.items = NULL, .labels = rows.labels, .row_count = ROW_COUNT},
    {.items = rows.items, .labels = NULL, .row_count = ROW_COUNT},
    {.items = rows.items, .labels = rows.labels, .row_count = 0},
    {.items = rows.items, .labels = rows.labels, .row_count = (size_t)(3 - 4)},
    {.items = rows.items, .labels = rows.labels, .row_count = (SIZE_MAX / WEIGHT_COUNT) + 1},
  };
  bool is_right = (model != NULL && are_refused(model, NULL, LOGISTIC_REGRESSION_BAD_ARGUMENT, SIZE_MAX));
  for (size_t i = 0; i < sizeof(wrong_rows) / sizeof(wrong_rows[0]); i++) {
    enum logistic_regression_status set = logistic_regression_set_weights(model, weights);
    enum logistic_regression_status expected = (i >= 3) ? LOGISTIC_REGRESSION_TOO_LARGE : LOGISTIC_REGRESSION_BAD_ARGUMENT;
    is_right = is_right && set == LOGISTIC_REGRESSION_OK && are_refused(model, &wrong_rows[i], expected, SIZE_MAX);
  }
  logistic_regression_destroy(&model);
  return unit_test_report("rows that are missing or too many", "are refused", is_right);
}

/**
 * Check the largest counts that an array can have, and the ones behind them. A wrong first label
 * ends the look at the rows before it leaves their arrays.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_largest_counts(void) {
  size_t largest_count = (size_t)PTRDIFF_MAX / sizeof(double);
  struct logistic_regression_settings settings = make_settings(LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 1, largest_count, 0.1);
  enum logistic_regression_status largest = logistic_regression_check_settings(&settings);
  settings.items_per_row++;
  enum logistic_regression_status larger = logistic_regression_check_settings(&settings);
  bool is_right = (largest == LOGISTIC_REGRESSION_OK && larger == LOGISTIC_REGRESSION_TOO_LARGE);
  size_t failure_count = unit_test_report("the items of a row", "may be as many as an array can have, and no more", is_right);

  settings = make_settings(LOGISTIC_REGRESSION_YES_OR_NO, 1, 1, 0.1);
  struct logistic_regression *model = NULL;
  enum logistic_regression_status created = logistic_regression_create(&settings, &model);
  double item = 1.0;
  double label = 2.0;
  struct logistic_regression_rows rows = {.items = &item, .labels = &label, .row_count = largest_count};
  largest = logistic_regression_fit(model, &rows, NULL);
  rows.row_count++;
  larger = logistic_regression_fit(model, &rows, NULL);
  logistic_regression_destroy(&model);
  is_right = (created == LOGISTIC_REGRESSION_OK && largest == LOGISTIC_REGRESSION_BAD_LABEL && larger == LOGISTIC_REGRESSION_TOO_LARGE);
  return failure_count + unit_test_report("the rows", "may be as many as an array can have, and no more", is_right);
}

/**
 * Check the calls with a model that is NULL, or without a place for the answer.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_missing_arguments(void) {
  struct test_rows room;
  struct logistic_regression_rows rows;
  struct logistic_regression *model = create_fitted(LOGISTIC_REGRESSION_YES_OR_NO, &room, &rows);
  double loss = 7.0;
  double numbers[WEIGHT_COUNT] = {7.0, 7.0, 7.0};
  struct logistic_regression_report report = {.step_count = 7, .loss = 7.0, .largest_move = 7.0, .wrong_row = 7};
  const enum logistic_regression_status answers[] = {
    logistic_regression_fit(NULL, &rows, &report),
    logistic_regression_fit(NULL, &rows, NULL),
    logistic_regression_predict(NULL, rows.items, numbers),
    logistic_regression_predict(model, NULL, numbers),
    logistic_regression_predict(model, rows.items, NULL),
    logistic_regression_copy_weights(NULL, numbers),
    logistic_regression_copy_weights(model, NULL),
    logistic_regression_set_weights(NULL, numbers),
    logistic_regression_set_weights(model, NULL),
    logistic_regression_calculate_loss(NULL, &rows, &loss),
    logistic_regression_calculate_loss(model, &rows, NULL),
    logistic_regression_calculate_gradient(NULL, &rows, numbers),
    logistic_regression_calculate_gradient(model, &rows, NULL),
  };
  size_t refused_count = 0;
  for (size_t i = 0; i < sizeof(answers) / sizeof(answers[0]); i++) {
    refused_count += (answers[i] == LOGISTIC_REGRESSION_BAD_ARGUMENT) ? 1 : 0;
  }
  size_t failure_count = unit_test_size("the calls with NULL that are refused", refused_count, sizeof(answers) / sizeof(answers[0]));
  bool is_untouched = (numbers[0] == 7.0 && numbers[1] == 7.0 && numbers[2] == 7.0);
  bool has_loss = !isnan(loss);
  failure_count += unit_test_report("the calls with NULL", "write NaN for the loss, and nothing into an array", is_untouched && !has_loss);
  bool has_numbers = has_report_numbers(&report);
  failure_count += unit_test_report("a fit without a model", "has an empty report", !has_numbers && report.wrong_row == SIZE_MAX);
  double before = room.items[0];
  enum logistic_regression_status shared = logistic_regression_predict(model, room.items, room.items);
  bool is_refused = (shared == LOGISTIC_REGRESSION_BAD_ARGUMENT && unit_test_is_same_number(room.items[0], before));
  failure_count += unit_test_report("a probability in the place of an item", "is refused, and the item stays", is_refused);
  double probability = 7.0;
  enum logistic_regression_status predicted = logistic_regression_predict(model, rows.items, &probability);
  logistic_regression_destroy(&model);
  bool is_probability = num_is_probability(probability);
  return failure_count + unit_test_report("the calls with NULL", "leave the weights alone", predicted == LOGISTIC_REGRESSION_OK && is_probability);
}

/**
 * Move the rows of a test, so that there is room for a gradient in front of the items, and in front
 * of the labels.
 *
 * @param struct test_rows *room
 *   The room of the rows. Receives 7 for each number in front of them.
 * @param struct logistic_regression_rows *rows
 *   The rows. They point to the new places then.
 * @param size_t label_count
 *   How many labels they have.
 */
static void make_room_in_front(struct test_rows *room, struct logistic_regression_rows *rows, size_t label_count) {
  memmove(&room->items[WEIGHT_COUNT], room->items, label_count * WEIGHT_COUNT * sizeof(room->items[0]));
  memmove(&room->labels[WEIGHT_COUNT], room->labels, label_count * sizeof(room->labels[0]));
  num_fill(7.0, room->items, WEIGHT_COUNT);
  num_fill(7.0, room->labels, WEIGHT_COUNT);
  rows->items = &room->items[WEIGHT_COUNT];
  rows->labels = &room->labels[WEIGHT_COUNT];
}

/**
 * Check that a gradient isn't written over the rows that it needs, wherever it shares a number with
 * them, and that it may stand right before them and right behind them.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_shared_gradient(void) {
  struct test_rows room;
  struct logistic_regression_rows rows;
  struct logistic_regression *model = create_fitted(LOGISTIC_REGRESSION_ONE_OF_SEVERAL, &room, &rows);
  size_t label_count = ROW_COUNT * ITEMS_PER_ROW;
  make_room_in_front(&room, &rows, label_count);
  const struct test_rows before = room;

  // The items and the labels begin at WEIGHT_COUNT. From 1 on, only the last number of a gradient
  // is one of theirs, and from their last number on, only the first one.
  size_t last_item = WEIGHT_COUNT + label_count * WEIGHT_COUNT - 1;
  size_t last_label = WEIGHT_COUNT + label_count - 1;
  double *const shared_places[] = {
    &room.items[1], &room.items[WEIGHT_COUNT], &room.items[last_item], &room.labels[1], &room.labels[WEIGHT_COUNT], &room.labels[last_label],
  };
  size_t refused_count = 0;
  for (size_t i = 0; i < sizeof(shared_places) / sizeof(shared_places[0]); i++) {
    enum logistic_regression_status status = logistic_regression_calculate_gradient(model, &rows, shared_places[i]);
    refused_count += (status == LOGISTIC_REGRESSION_BAD_ARGUMENT) ? 1 : 0;
  }
  size_t failure_count = unit_test_size("the gradients that share a number with the rows, and are refused", refused_count, sizeof(shared_places) / sizeof(shared_places[0]));
  bool has_items = unit_test_are_same_numbers(room.items, before.items, last_item + 1);
  bool has_labels = unit_test_are_same_numbers(room.labels, before.labels, last_label + 1);
  failure_count += unit_test_report("the rows after these gradients", "are as they were", has_items && has_labels);

  double gradient[WEIGHT_COUNT] = {7.0, 7.0, 7.0};
  enum logistic_regression_status apart = logistic_regression_calculate_gradient(model, &rows, gradient);
  double *const free_places[] = {&room.items[0], &room.items[last_item + 1], &room.labels[0], &room.labels[last_label + 1]};
  bool is_right = (apart == LOGISTIC_REGRESSION_OK);
  for (size_t i = 0; i < sizeof(free_places) / sizeof(free_places[0]); i++) {
    enum logistic_regression_status status = logistic_regression_calculate_gradient(model, &rows, free_places[i]);
    is_right = is_right && status == LOGISTIC_REGRESSION_OK && unit_test_are_same_numbers(free_places[i], gradient, WEIGHT_COUNT);
  }
  logistic_regression_destroy(&model);
  return failure_count + unit_test_report("a gradient right before or right behind the rows", "is the same as in an array of its own", is_right);
}

/**
 * Check that a loss can take the place of a number that it needs.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_loss_place(void) {
  struct test_rows room;
  struct logistic_regression_rows rows;
  struct logistic_regression *model = create_fitted(LOGISTIC_REGRESSION_YES_OR_NO, &room, &rows);
  const struct test_rows before = room;
  double loss = 7.0;
  enum logistic_regression_status apart = logistic_regression_calculate_loss(model, &rows, &loss);
  enum logistic_regression_status in_items = logistic_regression_calculate_loss(model, &rows, &room.items[1]);
  double item_loss = room.items[1];
  room = before;
  enum logistic_regression_status in_labels = logistic_regression_calculate_loss(model, &rows, &room.labels[1]);
  logistic_regression_destroy(&model);
  bool is_right = (apart == LOGISTIC_REGRESSION_OK && in_items == LOGISTIC_REGRESSION_OK && in_labels == LOGISTIC_REGRESSION_OK);
  bool is_same = unit_test_is_same_number(item_loss, loss) && unit_test_is_same_number(room.labels[1], loss);
  return unit_test_report("a loss in the place of an item or a label", "is the same as in a place of its own", is_right && is_same);
}

/**
 * Check a model that nothing has fitted.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_new_model(void) {
  const struct logistic_regression_settings settings = make_settings(LOGISTIC_REGRESSION_ONE_OF_SEVERAL, WEIGHT_COUNT, ITEMS_PER_ROW, 0.1);
  struct test_rows room;
  const struct logistic_regression_rows rows = write_random_rows(&settings, 52, ROW_COUNT, &room);
  struct logistic_regression *model = NULL;
  enum logistic_regression_status created = logistic_regression_create(&settings, &model);
  double weights[WEIGHT_COUNT] = {7.0, 7.0, 7.0};
  double probabilities[ITEMS_PER_ROW] = {7.0, 7.0, 7.0, 7.0};
  double gradient[WEIGHT_COUNT] = {7.0, 7.0, 7.0};
  double loss = 7.0;
  const enum logistic_regression_status answers[] = {
    logistic_regression_copy_weights(model, weights),
    logistic_regression_predict(model, rows.items, probabilities),
    logistic_regression_calculate_loss(model, &rows, &loss),
    logistic_regression_calculate_gradient(model, &rows, gradient),
  };
  logistic_regression_destroy(&model);
  bool is_right = (created == LOGISTIC_REGRESSION_OK && isnan(loss));
  for (size_t i = 0; i < sizeof(answers) / sizeof(answers[0]); i++) {
    is_right = is_right && answers[i] == LOGISTIC_REGRESSION_NO_WEIGHTS;
  }
  size_t number_count = count_numbers(weights, WEIGHT_COUNT) + count_numbers(probabilities, ITEMS_PER_ROW) + count_numbers(gradient, WEIGHT_COUNT);
  return unit_test_report("a new model", "has no weights, and gives NaN", is_right && number_count == 0);
}

/**
 * Check that weights which aren't finite are refused, and that the model keeps its own ones.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_wrong_weights(void) {
  struct test_rows room;
  struct logistic_regression_rows rows;
  struct logistic_regression *model = create_fitted(LOGISTIC_REGRESSION_YES_OR_NO, &room, &rows);
  double before[WEIGHT_COUNT];
  double after[WEIGHT_COUNT];
  const double with_nan[WEIGHT_COUNT] = {1.0, 2.0, NAN};
  const double with_infinity[WEIGHT_COUNT] = {-INFINITY, 2.0, 3.0};
  enum logistic_regression_status copied = logistic_regression_copy_weights(model, before);
  enum logistic_regression_status first = logistic_regression_set_weights(model, with_nan);
  enum logistic_regression_status second = logistic_regression_set_weights(model, with_infinity);
  enum logistic_regression_status copied_again = logistic_regression_copy_weights(model, after);
  logistic_regression_destroy(&model);
  bool is_right = (first == LOGISTIC_REGRESSION_NOT_FINITE && second == LOGISTIC_REGRESSION_NOT_FINITE);
  is_right = is_right && copied == LOGISTIC_REGRESSION_OK && copied_again == LOGISTIC_REGRESSION_OK;
  bool is_same = unit_test_are_same_numbers(before, after, WEIGHT_COUNT);
  return unit_test_report("weights that aren't finite", "are refused, and the old ones stay", is_right && is_same);
}

/**
 * Check that scores which aren't finite are no probability, no loss and no gradient.
 *
 * @param enum logistic_regression_kind kind
 *   What a row is.
 * @param const char *name
 *   What it is, for the line of the check.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_large_scores(enum logistic_regression_kind kind, const char *name) {
  struct test_rows room;
  struct logistic_regression_rows rows;
  struct logistic_regression *model = create_fitted(kind, &room, &rows);

  // The first two parts of each score are infinite, and they have opposite signs.
  const double weights[WEIGHT_COUNT] = {1e300, -1e300, 1.0};
  size_t item_count = ROW_COUNT * ((kind == LOGISTIC_REGRESSION_ONE_OF_SEVERAL) ? ITEMS_PER_ROW : 1);
  for (size_t i = 0; i < item_count; i++) {
    room.items[i * WEIGHT_COUNT] = 1e10;
    room.items[(i * WEIGHT_COUNT) + 1] = 1e10;
  }
  double loss = 7.0;
  double gradient[WEIGHT_COUNT] = {7.0, 7.0, 7.0};
  double probabilities[ITEMS_PER_ROW] = {NAN, NAN, NAN, NAN};
  probabilities[0] = 7.0;
  enum logistic_regression_status set = logistic_regression_set_weights(model, weights);
  const enum logistic_regression_status answers[] = {
    logistic_regression_predict(model, rows.items, probabilities),
    logistic_regression_calculate_loss(model, &rows, &loss),
    logistic_regression_calculate_gradient(model, &rows, gradient),
  };
  logistic_regression_destroy(&model);
  bool is_right = (set == LOGISTIC_REGRESSION_OK && isnan(loss));
  for (size_t i = 0; i < sizeof(answers) / sizeof(answers[0]); i++) {
    is_right = is_right && answers[i] == LOGISTIC_REGRESSION_OUT_OF_RANGE;
  }
  size_t number_count = count_numbers(probabilities, ITEMS_PER_ROW) + count_numbers(gradient, WEIGHT_COUNT);
  return unit_test_report(name, "give NaN", is_right && number_count == 0);
}

/**
 * Check that one item with a wrong number leaves no probability of its row.
 *
 * @param double number
 *   The wrong number.
 * @param const char *name
 *   What it is, for the line of the check.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_wrong_item(double number, const char *name) {
  struct test_rows room;
  struct logistic_regression_rows rows;
  struct logistic_regression *model = create_fitted(LOGISTIC_REGRESSION_ONE_OF_SEVERAL, &room, &rows);
  const double weights[WEIGHT_COUNT] = {1.0, 1e300, 1.0};
  enum logistic_regression_status set = logistic_regression_set_weights(model, weights);
  for (size_t i = 0; i < ITEMS_PER_ROW; i++) {
    room.items[(i * WEIGHT_COUNT) + 1] = (i == 1) ? number : 0.0;
  }
  double probabilities[ITEMS_PER_ROW] = {7.0, 7.0, 7.0, 7.0};
  enum logistic_regression_status status = logistic_regression_predict(model, rows.items, probabilities);
  logistic_regression_destroy(&model);
  size_t number_count = count_numbers(probabilities, ITEMS_PER_ROW);
  bool is_right = (set == LOGISTIC_REGRESSION_OK && status == LOGISTIC_REGRESSION_OUT_OF_RANGE);
  return unit_test_report(name, "has no probability", is_right && number_count == 0);
}

/** {@inheritdoc} */
size_t run_refusal_unit_tests(void) {
  size_t failure_count = check_missing_settings();
  for (size_t i = 0; i < sizeof(settings_tests) / sizeof(settings_tests[0]); i++) {
    failure_count += check_settings(&settings_tests[i]);
  }
  for (size_t i = 0; i < sizeof(rows_tests) / sizeof(rows_tests[0]); i++) {
    failure_count += check_rows(&rows_tests[i]);
  }
  failure_count += check_missing_rows();
  failure_count += check_largest_counts();
  failure_count += check_missing_arguments();
  failure_count += check_shared_gradient();
  failure_count += check_loss_place();
  failure_count += check_new_model();
  failure_count += check_wrong_weights();
  failure_count += check_large_scores(LOGISTIC_REGRESSION_YES_OR_NO, "scores of a yes or no that aren't numbers");
  failure_count += check_large_scores(LOGISTIC_REGRESSION_ONE_OF_SEVERAL, "scores of a choice that aren't numbers");
  failure_count += check_wrong_item(NAN, "a row with a number that is NaN");
  failure_count += check_wrong_item(1e10, "a row with a score of infinity");
  return failure_count + check_wrong_item(-1e10, "a row with a score of minus infinity");
}
