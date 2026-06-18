#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <omp.h>

#define N 512 

int main(int argc, char *argv[]) {
    int rank, size;
    double *A = NULL, *B = NULL, *C = NULL;
    double *A_local = NULL, *C_local = NULL;
    double start_time, end_time;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (N % size != 0) {
        if (rank == 0) {
            printf("Error: El tamano %d debe ser divisible por el numero de procesos %d.\n", N, size);
        }
        MPI_Finalize();
        return -1;
    }

    int filas_por_proceso = N / size;

    A_local = (double *)malloc(filas_por_proceso * N * sizeof(double));
    C_local = (double *)malloc(filas_por_proceso * N * sizeof(double));
    B = (double *)malloc(N * N * sizeof(double));

    if (rank == 0) {
        A = (double *)malloc(N * N * sizeof(double));
        C = (double *)malloc(N * N * sizeof(double));

        for (int i = 0; i < N * N; i++) {
            A[i] = 1.0; 
            B[i] = 2.0; 
        }
        printf("Iniciando calculo hibrido MPI + OpenMP con Matriz %dx%d...\n", N, N);
        start_time = MPI_Wtime(); 
    }

    MPI_Bcast(B, N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Scatter(A, filas_por_proceso * N, MPI_DOUBLE, 
                A_local, filas_por_proceso * N, MPI_DOUBLE, 
                0, MPI_COMM_WORLD);

    #pragma omp parallel
    {
        #pragma omp for
        for (int i = 0; i < filas_por_proceso; i++) {
            for (int j = 0; j < N; j++) {
                C_local[i * N + j] = 0.0;
                for (int k = 0; k < N; k++) {
                    C_local[i * N + j] += A_local[i * N + k] * B[k * N + j];
                }
            }
        }
    }

    MPI_Gather(C_local, filas_por_proceso * N, MPI_DOUBLE, 
               C, filas_por_proceso * N, MPI_DOUBLE, 
               0, MPI_COMM_WORLD);

    if (rank == 0) {
        end_time = MPI_Wtime();
        printf("Calculo completado.\n");
        printf("Tiempo total de ejecucion: %f segundos\n", end_time - start_time);
        
        free(A);
        free(C);
    }

    free(A_local);
    free(C_local);
    free(B);

    MPI_Finalize();
    return 0;
}
