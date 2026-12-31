#include "num.h"
#include <stdlib.h>

int num_insert_known(const num_csr L, const double *f, const int *known, const double *u,
                     int *indptr, int *indices, double *data, double *b) {
    // The unknown points get new numbers 0, 1, 2, ...
    int *number = (int *)malloc(sizeof(int) * L.n);
    int n = 0;
    for (int i = 0; i < L.n; i++) {
        if (!known[i]) {
            number[i] = n;
            n++;
        }
    }

    // go through L line by line, and write the new matrix
    int pos = 0; // write-position for indices and data
    for (int i = 0; i < L.n; i++) {
        if (known[i]) continue; // u[i] is known, so we need no equation for it

        int line = number[i];
        indptr[line] = pos;
        b[line] = f[i];
        for (int k = L.indptr[i]; k < L.indptr[i + 1]; k++) {
            int j = L.indices[k]; // this entry is multiplied with u[j]
            if (known[j]) {
                b[line] -= L.data[k] * u[j]; // just a number: move it to the right-hand side
            } else {
                indices[pos] = number[j];
                data[pos] = L.data[k];
                pos++;
            }
        }
    }
    indptr[n] = pos;
    free(number);
    return n;
}
