#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <omp.h>

// Tamaño de la matriz N x N
#define N 512 

int main(int argc, char *argv[]) {
    int rank, size;
    double *A = NULL, *B = NULL, *C = NULL;
    double *A_local = NULL, *C_local = NULL;
    double start_time, end_time;

    // Inicialización del entorno MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Validación para asegurar un reparto equitativo de carga
    if (N % size != 0) {
        if (rank == 0) {
            printf("Error: El tamano %d debe ser divisible por el numero de procesos %d.\n", N, size);
        }
        MPI_Finalize();
        return -1;
    }

    int filas_por_proceso = N / size;

    // Asignación de memoria local para cada proceso
    A_local = (double *)malloc(filas_por_proceso * N * sizeof(double));
    C_local = (double *)malloc(filas_por_proceso * N * sizeof(double));
    B = (double *)malloc(N * N * sizeof(double));

    // El Proceso 0 (Maestro) inicializa las matrices
    if (rank == 0) {
        A = (double *)malloc(N * N * sizeof(double));
        C = (double *)malloc(N * N * sizeof(double));

        for (int i = 0; i < N * N; i++) {
            A[i] = 1.0; 
            B[i] = 2.0; 
        }
        printf("Iniciando calculo hibrido MPI + OpenMP con Matriz %dx%d...\n", N, N);
        start_time = MPI_Wtime(); // Inicia el cronómetro
    }

    // Dif
