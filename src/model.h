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
 * @file model.h
 * @brief What a model holds.
 */

#ifndef MODEL_H
#define MODEL_H

#include <stdbool.h>
#include <stddef.h>
#include <matrixmath.h>
#include "../include/logistic_regression.h"

/**
 * A model. Everything but the weights is room for a fit, and has no meaning between two calls.
 */
struct logistic_regression {

  /**
   * What the model is.
   *
   * @var struct logistic_regression_settings settings.
   */
  struct logistic_regression_settings settings;

  /**
   * Whether the weights are those of a fit, or of the program. They are NaN otherwise.
   *
   * @var bool has_weights.
   */
  bool has_weights;

  /**
   * The most items that go through a sum together: those of a row, or a few rows of one item each.
   *
   * @var size_t block_size.
   */
  size_t block_size;

  /**
   * The weights, weight_count of them, as in the three arrays below.
   *
   * @var double *weights.
   */
  double *weights;

  /**
   * The weights after a part of a step.
   *
   * @var double *candidate.
   */
  double *candidate;

  /**
   * The mean of the items of one row, under their probabilities.
   *
   * @var double *mean_item.
   */
  double *mean_item;

  /**
   * The squares of these means, added up over the rows. They are 0 for a yes or no.
   *
   * @var double *mean_squares.
   */
  double *mean_squares;

  /**
   * The scores of a block of items: the weights times the numbers of each. There are block_size of
   * them, as in the two arrays below.
   *
   * @var double *scores.
   */
  double *scores;

  /**
   * The probability of each item less its label.
   *
   * @var double *residuals.
   */
  double *residuals;

  /**
   * How much the square of each item counts in the Hessian.
   *
   * @var double *curvatures.
   */
  double *curvatures;

  /**
   * The gradient.
   *
   * @var struct vector *gradient.
   */
  struct vector *gradient;

  /**
   * The step of Newton's method, which is subtracted from the weights.
   *
   * @var struct vector *step.
   */
  struct vector *step;

  /**
   * The second derivatives.
   *
   * @var struct matrix *hessian.
   */
  struct matrix *hessian;

  /**
   * The Cholesky factor of the Hessian.
   *
   * @var struct matrix *factor.
   */
  struct matrix *factor;
};

#endif // MODEL_H
