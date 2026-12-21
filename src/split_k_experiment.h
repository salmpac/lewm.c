#ifndef LEWM_SPLIT_K_EXPERIMENT_H
#define LEWM_SPLIT_K_EXPERIMENT_H

// Count host dispatches, including those recorded during CUDA Graph capture.
struct SplitKExperiment {
    bool report = false;
    int requested = 0;
    unsigned long long dispatches = 0;
    int smallest = 0, largest = 0;

    int select(int original, int k, int tile) {
        if (!report) return original;
        int tiles = 1+(k-1)/tile;
        int parts = requested ? (requested<tiles ? requested : tiles) : original;
        if (!dispatches || parts<smallest) smallest=parts;
        if (parts>largest) largest=parts;
        ++dispatches;
        return parts;
    }
};

#endif
