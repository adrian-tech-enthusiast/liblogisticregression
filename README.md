# liblogisticregression

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/liblogisticregression/actions/workflows/unit-tests.yml) |

A small C library for logistic regression: a model that turns numbers into the probability of a yes,
or of each of several items. It is small, it trains in moments, and each of its weights can be read.
So it is the first model to try, and the one that a larger model has to beat.

## Features

- **Yes or no:** each row is one item with a label, and the model gives its probability.
- **One of several:** each row has several items, and exactly one of them was chosen. One set of
  weights gives each item its probability.
- **The one best answer:** Newton's method finds the weights with the smallest loss, mostly in less
  than ten steps. There is no learning rate to choose.
- **No answer that only looks like one:** when the rows don't decide the weights, or the fit hasn't
  settled, the model has no weights, and a status says why.
- **A penalty on the weights,** apart from as many of the first ones as you like, such as the
  intercept.
- **The same rows give the same bits** each time.
- **Nothing hidden:** only the creation of a model asks for memory, and the library prints nothing.
  Several threads can predict with one model at the same time.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| [McFadden (1974)](https://eml.berkeley.edu/reprints/mcfadden/zarembka.pdf), formulas 16, 18, 19 and 20 | the probabilities of several items, their loss, its gradient and its Hessian, divided by the number of rows | `LOGISTIC_REGRESSION_ONE_OF_SEVERAL` |
| [Boyd and Vandenberghe (2004)](https://web.stanford.edu/~boyd/cvxbook/), algorithm 9.5 | Newton's method with a line search. Here a step is halved until the loss doesn't rise | `logistic_regression_fit()` |

## Requirements

You need a C compiler, such as `gcc` or `clang`. These two libraries come first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [4.3.0](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v4.3.0) or later | gives the memory of a model |
| [libmatrixmath](https://github.com/adrian-tech-enthusiast/libmatrixmath#installation) | [5.1.3](https://github.com/adrian-tech-enthusiast/libmatrixmath/releases/tag/v5.1.3) or later | adds up the products of the rows, and solves the equations of a step |

The build also needs these three, of which it takes only headers. `.github/build.sh` fetches them. A
program that uses liblogisticregression doesn't need them:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [2.2.1](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v2.2.1) or later | adds up products, and answers small questions about numbers |
| [libactivation](https://github.com/adrian-tech-enthusiast/libactivation#installation) | [4.1.0](https://github.com/adrian-tech-enthusiast/libactivation/releases/tag/v4.1.0) or later | has the sigmoid and the softmax |
| [libloss](https://github.com/adrian-tech-enthusiast/libloss#installation) | [3.1.0](https://github.com/adrian-tech-enthusiast/libloss/releases/tag/v3.1.0) or later | has the loss of a row |

Only the tests need [libtest](https://github.com/adrian-tech-enthusiast/libtest),
[libgradientcheck](https://github.com/adrian-tech-enthusiast/libgradientcheck),
[libparameter](https://github.com/adrian-tech-enthusiast/libparameter) and
[libprng](https://github.com/adrian-tech-enthusiast/libprng), and `.github/build.sh` fetches them.

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/liblogisticregression/releases). These
commands install version 1.0.3:

1. Install liballocator and libmatrixmath, and then download the library and its two headers:

   ```bash
   VERSION=v1.0.3
   sudo curl -fL https://github.com/adrian-tech-enthusiast/liblogisticregression/releases/download/$VERSION/liblogisticregression.so.1 -o /usr/local/lib/liblogisticregression.so.1
   sudo ln -sf liblogisticregression.so.1 /usr/local/lib/liblogisticregression.so
   for header in logistic_regression logistic_regression_status_codes; do
     sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/liblogisticregression/$VERSION/include/$header.h -o /usr/local/include/$header.h
   done
   ```

2. Tell the system where it is. The second command prints the path when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep liblogisticregression.so
   ```

To put the library into your program instead, download `liblogisticregression.a` from the same
release, and `libmatrixmath.a` and `liballocator.a` from their own, and link them in this order:

```bash
gcc -o my_program my_program.c liblogisticregression.a libmatrixmath.a liballocator.a -lm
```

To build the library yourself, clone the repository, run `.github/build.sh`, and then
`sudo .github/build.sh install`, which writes to `/usr/local`, or to the folder in `PREFIX`. It
compiles with `-ffp-contract=off`, so the weights have the same bits with every instruction set of a
64-bit x86 machine.

## Usage

### Example 1: yes or no

Eight students have studied for some hours, and half of them have passed. The model learns how the
hours change the probability. Each item begins with 1, which gives the model an intercept:

```c
#include <stdio.h>
#include <stdlib.h>
#include <logistic_regression.h>

static const double items[] = {
  1.0, 0.5,
  1.0, 1.0,
  1.0, 1.5,
  1.0, 2.0,
  1.0, 2.5,
  1.0, 3.0,
  1.0, 3.5,
  1.0, 4.0,
};
static const double passed[] = {0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0};

static enum logistic_regression_status learn(struct logistic_regression *model) {
  const struct logistic_regression_rows rows = {.items = items, .labels = passed, .row_count = 8};
  struct logistic_regression_report report;
  enum logistic_regression_status status = logistic_regression_fit(model, &rows, &report);
  if (status != LOGISTIC_REGRESSION_OK) {
    return status;
  }
  double weights[2];
  status = logistic_regression_copy_weights(model, weights);
  if (status != LOGISTIC_REGRESSION_OK) {
    return status;
  }
  printf("After %zu steps, the intercept is %.3f and the weight of an hour %.3f.\n", report.step_count, weights[0], weights[1]);

  double next[2] = {1.0, 2.75};
  double probability;
  status = logistic_regression_predict(model, next, &probability);
  if (status == LOGISTIC_REGRESSION_OK) {
    printf("With 2.75 hours, the probability is %.2f.\n", probability);
  }
  return status;
}

int main(void) {
  const struct logistic_regression_settings settings = {
    .kind = LOGISTIC_REGRESSION_YES_OR_NO,
    .weight_count = 2,
    .items_per_row = 1,
    .unpenalized_count = 1, // The intercept has no penalty.
    .penalty = 0.05,
    .step_limit = LOGISTIC_REGRESSION_USUAL_STEP_LIMIT,
    .tolerance = LOGISTIC_REGRESSION_USUAL_TOLERANCE,
  };
  struct logistic_regression *model = NULL;
  enum logistic_regression_status status = logistic_regression_create(&settings, &model);
  if (status == LOGISTIC_REGRESSION_OK) {
    status = learn(model);
  }
  logistic_regression_destroy(&model);
  if (status != LOGISTIC_REGRESSION_OK) {
    const char *reason = logistic_regression_status_text(status);
    fprintf(stderr, "Error: %s\n", reason);
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
```

It prints:

```text
After 6 steps, the intercept is -3.441 and the weight of an hour 1.529.
With 2.75 hours, the probability is 0.68.
```

### Example 2: one of several

Six people chose one of three ways to work. An item has the hours and the price of a way, and the
label 1 stands behind the one that they took. There is no intercept, because a number that is the
same for each way would change nothing:

```c
#include <stdio.h>
#include <stdlib.h>
#include <logistic_regression.h>

static const double ways[] = {
  0.5, 4.0, 0.9, 2.0, 1.4, 0.0,
  0.4, 5.0, 0.6, 2.0, 1.9, 0.0,
  0.3, 3.0, 0.8, 2.5, 0.9, 0.0,
  0.7, 6.0, 1.0, 2.0, 1.2, 0.0,
  0.2, 2.0, 0.7, 2.0, 1.5, 0.0,
  0.6, 4.5, 1.1, 1.5, 2.5, 0.0,
};
static const double taken[] = {
  1.0, 0.0, 0.0,
  0.0, 1.0, 0.0,
  0.0, 0.0, 1.0,
  0.0, 0.0, 1.0,
  1.0, 0.0, 0.0,
  0.0, 1.0, 0.0,
};

static enum logistic_regression_status learn(struct logistic_regression *model) {
  const struct logistic_regression_rows rows = {.items = ways, .labels = taken, .row_count = 6};
  enum logistic_regression_status status = logistic_regression_fit(model, &rows, NULL);
  if (status != LOGISTIC_REGRESSION_OK) {
    return status;
  }
  const double today[] = {0.5, 3.0, 0.8, 2.0, 1.6, 0.0};
  double probabilities[3];
  status = logistic_regression_predict(model, today, probabilities);
  if (status == LOGISTIC_REGRESSION_OK) {
    printf("car %.2f, bus %.2f, bicycle %.2f\n", probabilities[0], probabilities[1], probabilities[2]);
  }
  return status;
}

int main(void) {
  const struct logistic_regression_settings settings = {
    .kind = LOGISTIC_REGRESSION_ONE_OF_SEVERAL,
    .weight_count = 2,
    .items_per_row = 3,
    .penalty = 0.01,
    .step_limit = LOGISTIC_REGRESSION_USUAL_STEP_LIMIT,
    .tolerance = LOGISTIC_REGRESSION_USUAL_TOLERANCE,
  };
  struct logistic_regression *model = NULL;
  enum logistic_regression_status status = logistic_regression_create(&settings, &model);
  if (status == LOGISTIC_REGRESSION_OK) {
    status = learn(model);
  }
  logistic_regression_destroy(&model);
  if (status != LOGISTIC_REGRESSION_OK) {
    const char *reason = logistic_regression_status_text(status);
    fprintf(stderr, "Error: %s\n", reason);
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
```

It prints:

```text
car 0.49, bus 0.40, bicycle 0.11
```

### What a fit needs

- **Columns of about the same size.** The penalty and the tolerance are the same for each weight. A
  column of numbers around 1e8 has a weight around 1e-8, and a tolerance of 1e-10 promises only two
  digits of it. Standardize such columns first.
- **Rows that decide the weights.** They don't when two columns are equal, when one is the sum of
  others, or when a line separates every yes from every no. With several items in a row, neither
  does a column that is the same for all items of each row. A penalty on every weight helps.
- **Labels of 0 and 1.** With several items in a row, exactly one label of each row is 1.

The fit refuses all others. For rows with several items, a Cholesky factorization alone isn't enough
to see that nothing decides the weights: in random trials it let 39% of such rows pass, because the
rounding left a tiny number where a 0 belongs.

### Compiling

Save an example as `my_program.c`, and link it with the library:

```bash
gcc -o my_program my_program.c -llogisticregression -lmatrixmath -lallocator -lm
```

## API

Each function is described in [`include/logistic_regression.h`](include/logistic_regression.h):

| Function | What it does |
|---|---|
| `enum logistic_regression_status logistic_regression_check_settings(const struct logistic_regression_settings *settings)` | tells whether a model can have these settings |
| `enum logistic_regression_status logistic_regression_create(const struct logistic_regression_settings *settings, struct logistic_regression **model_out)` | creates a model, which has no weights yet |
| `void logistic_regression_destroy(struct logistic_regression **model)` | frees it, and sets the pointer to `NULL` |
| `enum logistic_regression_status logistic_regression_fit(struct logistic_regression *model, const struct logistic_regression_rows *rows, struct logistic_regression_report *report_out)` | finds the best weights for the rows. The report may be `NULL` |
| `enum logistic_regression_status logistic_regression_predict(const struct logistic_regression *model, const double *items, double *probabilities_out)` | gives the probability of a yes, or that of each item of a row |
| `enum logistic_regression_status logistic_regression_copy_weights(const struct logistic_regression *model, double *weights_out)` | copies the weights out of the model |
| `enum logistic_regression_status logistic_regression_set_weights(struct logistic_regression *model, const double *weights)` | gives the model its weights, such as those of an earlier fit |
| `enum logistic_regression_status logistic_regression_calculate_loss(struct logistic_regression *model, const struct logistic_regression_rows *rows, double *loss_out)` | calculates the mean loss of the rows plus the penalty |
| `enum logistic_regression_status logistic_regression_calculate_gradient(struct logistic_regression *model, const struct logistic_regression_rows *rows, double *gradient_out)` | calculates the gradient of that loss |

What a model is, in `struct logistic_regression_settings`:

| Field | What it is |
|---|---|
| `kind` | `LOGISTIC_REGRESSION_YES_OR_NO` or `LOGISTIC_REGRESSION_ONE_OF_SEVERAL` |
| `weight_count` | how many numbers an item has, and so how many weights the model has |
| `items_per_row` | how many items a row has: 1 for a yes or no |
| `unpenalized_count` | how many of the first weights have no penalty: 1 for an intercept |
| `penalty` | half of it times the sum of the squared weights is added to the loss |
| `step_limit` | after how many steps a fit gives up, `LOGISTIC_REGRESSION_USUAL_STEP_LIMIT` or your own number |
| `tolerance` | a fit has settled when no weight moves by more, `LOGISTIC_REGRESSION_USUAL_TOLERANCE` or your own number |

What it learns from, in `struct logistic_regression_rows`: the `items` one after the other, the
`labels`, and the `row_count`. What a fit did, in `struct logistic_regression_report`: the
`step_count`, the `loss`, the `largest_move` of the last step, and the `wrong_row`.

[`include/logistic_regression_status_codes.h`](include/logistic_regression_status_codes.h) has every
answer, and `logistic_regression_status_text()`, which gives the sentence for one:

| Status | When |
|---|---|
| `LOGISTIC_REGRESSION_OK` | it worked |
| `LOGISTIC_REGRESSION_BAD_ARGUMENT` | a pointer is `NULL`, a count is 0, the settings don't fit together, or a place for an answer shares memory with the rows |
| `LOGISTIC_REGRESSION_NO_MEMORY` | there is not enough memory for the model |
| `LOGISTIC_REGRESSION_TOO_LARGE` | a count is too large, such as one that went below 0: no array can have all the numbers of the model or of its rows |
| `LOGISTIC_REGRESSION_NOT_FINITE` | an item or a weight that you gave is NaN or infinite |
| `LOGISTIC_REGRESSION_BAD_LABEL` | a label is neither 0 nor 1 |
| `LOGISTIC_REGRESSION_NO_SINGLE_CHOICE` | a row of several items doesn't have exactly one label of 1 |
| `LOGISTIC_REGRESSION_NO_BEST_WEIGHTS` | the rows don't decide the weights |
| `LOGISTIC_REGRESSION_NO_LOWER_LOSS` | no part of a step lowers the loss |
| `LOGISTIC_REGRESSION_NOT_SETTLED` | the weights still moved after the last step |
| `LOGISTIC_REGRESSION_OUT_OF_RANGE` | the numbers grew too large for a double |
| `LOGISTIC_REGRESSION_NO_WEIGHTS` | nothing has fitted the model, or its last fit was refused |

## How it is built

The library has these parts, one file each in `src/`:

| File | Its part |
|---|---|
| `settings.c` | tells whether the settings fit together |
| `model.c` | creates and frees a model, and gives it its weights |
| `rows.c` | looks at each label and each number before a fit |
| `objective.c` | the loss, its gradient and its Hessian. Their sums over the items come from libmatrixmath |
| `fit.c` | the steps of Newton's method |
| `predict.c` | the probabilities of a row |
| `status_codes.c` | the sentence for each answer |

This is the way of `logistic_regression_fit()`:

1. It looks at all rows. A wrong one is refused, and the report has its number.
2. It begins with weights of 0, and calculates the loss.
3. It calculates the gradient and the Hessian, and solves for the step with a Cholesky
   factorization. At the first step, it also looks whether the rows decide the weights.
4. It takes the whole step, or a half, a quarter and so on, until the loss doesn't rise.
5. It ends when the step moves no weight by more than the tolerance, and goes back to 3 otherwise.

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

What you send in comes under Apache-2.0 too, as section 5 of the license says.

## License

[Apache License 2.0](LICENSE). You may use, change and pass on the library, also in a program that
is closed or sold. The license, the copyright lines and [NOTICE](NOTICE) have to stay with it, and a
file that you change has to say so.

To credit the library, name it with its author and its address:

> liblogisticregression by Adrián Morelos,
> https://github.com/adrian-tech-enthusiast/liblogisticregression

[CITATION.cff](CITATION.cff) has the same for a program that writes a list of references.

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
