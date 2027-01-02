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
 * @file logistic_regression.h
 * @brief The model that turns numbers into the probability of a yes, or of each of several items.
 *
 * It is small, it trains in moments, and each of its weights can be read. So it is the first model
 * to try, and the one that a larger model has to beat.
 *
 *   struct logistic_regression_settings settings = {
 *     .kind = LOGISTIC_REGRESSION_YES_OR_NO,
 *     .weight_count = 2,
 *     .items_per_row = 1,
 *     .unpenalized_count = 1,
 *     .penalty = 0.01,
 *     .step_limit = LOGISTIC_REGRESSION_USUAL_STEP_LIMIT,
 *     .tolerance = LOGISTIC_REGRESSION_USUAL_TOLERANCE,
 *   };
 *   struct logistic_regression *model = NULL;
 *   enum logistic_regression_status status = logistic_regression_create(&settings, &model);
 *   ...
 *   struct logistic_regression_rows rows = {.items = items, .labels = labels, .row_count = 6};
 *   status = logistic_regression_fit(model, &rows, NULL);
 *   ...
 *   status = logistic_regression_predict(model, item, &probability);
 *   ...
 *   logistic_regression_destroy(&model);
 *
 * What a program has to know:
 *
 * - There is no hidden intercept. An item that begins with 1.0 gives the model one, as its first
 *   weight.
 * - The penalty pulls each weight towards 0 by the same rule, and the tolerance is the same
 *   distance for each of them. So give the model columns of about the same size, such as
 *   standardized ones. A column of numbers around 1e8 has a weight around 1e-8, and a tolerance of
 *   1e-10 promises only two digits of it.
 * - The fit finds the one best answer. When there is none, it refuses: nothing that looks like
 *   weights is left behind.
 * - After a refusal, an array that the call should have written is NaN, and only a wrong call
 *   (LOGISTIC_REGRESSION_BAD_ARGUMENT) leaves it as it was.
 *
 * The loss, the gradient and the Hessian of several items are formulas 18, 19 and 20 of McFadden,
 * divided by the number of rows, and the probabilities are his formula 16. The fit is Newton's
 * method with a line search, algorithm 9.5 of Boyd and Vandenberghe. Each step is halved until the
 * loss doesn't rise, and the fit ends when no weight moves by more than the tolerance.
 *
 * The same rows give the same bits each time. The library prints nothing. Several threads can
 * predict with one model at the same time. Every function that takes a model without const changes
 * it: one thread at a time then, and no other one that uses the model.
 *
 * @see https://eml.berkeley.edu/reprints/mcfadden/zarembka.pdf
 *   McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In P. Zarembka
 *   (ed.), Frontiers in Econometrics, 105-142. Academic Press.
 * @see https://web.stanford.edu/~boyd/cvxbook/
 *   Boyd, S. and Vandenberghe, L. (2004). Convex Optimization. Cambridge University Press.
 */

#ifndef LOGISTIC_REGRESSION_H
#define LOGISTIC_REGRESSION_H

#include <stddef.h>
#include "logistic_regression_status_codes.h"

/**
 * The usual number of steps at most. A fit of well scaled items needs fewer than ten.
 */
#define LOGISTIC_REGRESSION_USUAL_STEP_LIMIT 50

/**
 * The usual distance at which a fit has settled.
 */
#define LOGISTIC_REGRESSION_USUAL_TOLERANCE 1e-10

/**
 * What a row is. The entries begin with 1, so a kind that nobody chose is refused.
 */
enum logistic_regression_kind {

  /**
   * A row is one item with a label of its own. The model gives the probability that it is 1, with a
   * sigmoid.
   */
  LOGISTIC_REGRESSION_YES_OR_NO = 1,

  /**
   * A row has several items, and exactly one of them was chosen. One set of weights gives each item
   * its probability, with a softmax over the items of the row.
   */
  LOGISTIC_REGRESSION_ONE_OF_SEVERAL = 2,
};

/**
 * What a model is, and how it is fitted.
 */
struct logistic_regression_settings {

  /**
   * What a row is.
   *
   * @var enum logistic_regression_kind kind.
   */
  enum logistic_regression_kind kind;

  /**
   * How many numbers an item has, and so how many weights the model has, at least 1.
   *
   * @var size_t weight_count.
   */
  size_t weight_count;

  /**
   * How many items a row has: 1 for a yes or no, and at least 1 otherwise.
   *
   * @var size_t items_per_row.
   */
  size_t items_per_row;

  /**
   * How many of the first weights have no penalty: 1 for an intercept, 0 for none of them. With
   * several items in a row, a number that is the same for all items of each row changes no
   * probability. The weight of such a column needs a penalty, or a fit is refused with
   * LOGISTIC_REGRESSION_NO_BEST_WEIGHTS.
   *
   * @var size_t unpenalized_count.
   */
  size_t unpenalized_count;

  /**
   * The penalty: half of it times the sum of the squared weights is added to the loss. It is above
   * 0 and finite. A model without a penalty says so with an unpenalized_count of all weights, and
   * the penalty is 0 then.
   *
   * @var double penalty.
   */
  double penalty;

  /**
   * After how many steps a fit gives up, at least 1.
   *
   * @var size_t step_limit.
   */
  size_t step_limit;

  /**
   * A fit has settled when no weight moves by more than this: above 0 and finite. Each step about
   * doubles the digits that are right, so the last one leaves far less than the tolerance.
   *
   * @var double tolerance.
   */
  double tolerance;
};

/**
 * The rows that a model learns from. The library only reads them.
 */
struct logistic_regression_rows {

  /**
   * The items, one after the other: row_count * items_per_row items of weight_count numbers each.
   *
   * @var const double *items.
   */
  const double *items;

  /**
   * The label of each item, 0 or 1. With several items in a row, exactly one label of each row is
   * 1.
   *
   * @var const double *labels.
   */
  const double *labels;

  /**
   * How many rows there are, at least 1.
   *
   * @var size_t row_count.
   */
  size_t row_count;
};

/**
 * What a fit did. It is written after a refusal too.
 */
struct logistic_regression_report {

  /**
   * How many steps it took.
   *
   * @var size_t step_count.
   */
  size_t step_count;

  /**
   * The mean loss of the rows plus the penalty, at the last weights, or NaN when it was never
   * calculated.
   *
   * @var double loss.
   */
  double loss;

  /**
   * How far the last step would move the weight that it moves most, or NaN without a step.
   *
   * @var double largest_move.
   */
  double largest_move;

  /**
   * The first row with a wrong label or a number that isn't finite, counted from 0, or SIZE_MAX
   * when no row is wrong.
   *
   * @var size_t wrong_row.
   */
  size_t wrong_row;
};

/**
 * A model: its settings, its weights, and the room for a fit.
 */
struct logistic_regression;

/**
 * Tell whether a model can have these settings.
 *
 * @param const struct logistic_regression_settings *settings
 *   The settings.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK, LOGISTIC_REGRESSION_BAD_ARGUMENT, or LOGISTIC_REGRESSION_TOO_LARGE.
 */
enum logistic_regression_status logistic_regression_check_settings(const struct logistic_regression_settings *settings);

/**
 * Create a model. It has no weights yet: logistic_regression_fit() finds them, or
 * logistic_regression_set_weights() takes those of an earlier fit. No other function needs memory.
 *
 * @param const struct logistic_regression_settings *settings
 *   The settings. The model has a copy.
 * @param struct logistic_regression **model_out
 *   Receives the model, which logistic_regression_destroy() frees, or NULL after a refusal.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK, or why there is no model: LOGISTIC_REGRESSION_BAD_ARGUMENT,
 *   LOGISTIC_REGRESSION_TOO_LARGE, or LOGISTIC_REGRESSION_NO_MEMORY.
 */
enum logistic_regression_status logistic_regression_create(const struct logistic_regression_settings *settings, struct logistic_regression **model_out);

/**
 * Free a model, and set the pointer of the program to NULL.
 *
 * @param struct logistic_regression **model
 *   The address of the pointer. NULL is allowed, and so is a pointer that is NULL: nothing happens
 *   then.
 */
void logistic_regression_destroy(struct logistic_regression **model);

/**
 * Find the weights with the smallest loss: the mean loss of the rows plus the penalty. Each fit
 * begins with weights of 0, so an earlier one changes nothing.
 *
 * @param struct logistic_regression *model
 *   The model. After each refusal it has no weights, also when it had some before.
 * @param const struct logistic_regression_rows *rows
 *   The rows.
 * @param struct logistic_regression_report *report_out
 *   Receives what the fit did. It may be NULL.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK: the weights are there.
 *   LOGISTIC_REGRESSION_BAD_ARGUMENT, or LOGISTIC_REGRESSION_TOO_LARGE for too many rows.
 *   LOGISTIC_REGRESSION_NOT_FINITE, LOGISTIC_REGRESSION_BAD_LABEL, or
 *   LOGISTIC_REGRESSION_NO_SINGLE_CHOICE for a wrong row, whose number is in the report.
 *   LOGISTIC_REGRESSION_NO_BEST_WEIGHTS, LOGISTIC_REGRESSION_NO_LOWER_LOSS,
 *   LOGISTIC_REGRESSION_NOT_SETTLED, or LOGISTIC_REGRESSION_OUT_OF_RANGE when the rows are right
 *   and no answer was found.
 */
enum logistic_regression_status logistic_regression_fit(struct logistic_regression *model, const struct logistic_regression_rows *rows, struct logistic_regression_report *report_out);

/**
 * Give the probabilities of one row: one number for a yes or no, and one for each item otherwise.
 *
 * @param const struct logistic_regression *model
 *   The model.
 * @param const double *items
 *   The items of the row, items_per_row times weight_count numbers.
 * @param double *probabilities_out
 *   Receives items_per_row probabilities. It shares no memory with the items. The probabilities are
 *   NaN after each refusal but LOGISTIC_REGRESSION_BAD_ARGUMENT, which writes nothing.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK, LOGISTIC_REGRESSION_BAD_ARGUMENT, LOGISTIC_REGRESSION_NO_WEIGHTS, or
 *   LOGISTIC_REGRESSION_OUT_OF_RANGE when a score isn't finite, as for an item that isn't.
 */
enum logistic_regression_status logistic_regression_predict(const struct logistic_regression *model, const double *items, double *probabilities_out);

/**
 * Copy the weights out of a model, to read or to save them.
 *
 * @param const struct logistic_regression *model
 *   The model.
 * @param double *weights_out
 *   Receives weight_count weights, or NaN for each one when the model has none.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK, LOGISTIC_REGRESSION_BAD_ARGUMENT, or LOGISTIC_REGRESSION_NO_WEIGHTS.
 */
enum logistic_regression_status logistic_regression_copy_weights(const struct logistic_regression *model, double *weights_out);

/**
 * Give a model its weights, such as those of an earlier fit.
 *
 * @param struct logistic_regression *model
 *   The model. After a refusal it has the weights that it had.
 * @param const double *weights
 *   The weight_count weights.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK, LOGISTIC_REGRESSION_BAD_ARGUMENT, or LOGISTIC_REGRESSION_NOT_FINITE.
 */
enum logistic_regression_status logistic_regression_set_weights(struct logistic_regression *model, const double *weights);

/**
 * Calculate what a fit makes small, at the weights of the model: the mean loss of the rows plus the
 * penalty.
 *
 * @param struct logistic_regression *model
 *   The model. Its weights stay as they are.
 * @param const struct logistic_regression_rows *rows
 *   The rows.
 * @param double *loss_out
 *   Receives the loss in nats, or NaN after a refusal. It may be one of the numbers of the rows,
 *   because it is written last.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK, LOGISTIC_REGRESSION_NO_WEIGHTS, LOGISTIC_REGRESSION_OUT_OF_RANGE, or
 *   what logistic_regression_fit() says about a wrong call and about wrong rows.
 */
enum logistic_regression_status logistic_regression_calculate_loss(struct logistic_regression *model, const struct logistic_regression_rows *rows, double *loss_out);

/**
 * Calculate the gradient of that loss, at the weights of the model.
 *
 * @param struct logistic_regression *model
 *   The model. Its weights stay as they are.
 * @param const struct logistic_regression_rows *rows
 *   The rows.
 * @param double *gradient_out
 *   Receives weight_count numbers, or NaN for each one after a refusal. It shares no memory with
 *   the rows: such a call is refused with LOGISTIC_REGRESSION_BAD_ARGUMENT, and writes nothing.
 *
 * @return enum logistic_regression_status
 *   The same answers as logistic_regression_calculate_loss().
 */
enum logistic_regression_status logistic_regression_calculate_gradient(struct logistic_regression *model, const struct logistic_regression_rows *rows, double *gradient_out);

#endif // LOGISTIC_REGRESSION_H
