#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <omp.h>

// Definimos el tamaño de la matriz N x N
// Usamos 512 para tener una carga de trabajo representativa pero rapida de probar
#define N 512 

int main(int argc, char *argv[]) {
    int rank, size;
    double *A = NULL, *B = NULL, *C = NULL;
    double *A_local = NULL, *C_local = NULL;
    double start_time, end_time;

    // ==========================================
    // 1. Inicializacion del Entorno MPI
    // ==========================================
    MPI_Init(&argc, &argv);
    // Obtiene el identificador (rank) de este proceso especifico
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    // Obtiene el numero total de procesos que se estan ejecutando
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Validacion: Garantizar que las filas se puedan dividir equitativamente
    if (N % size != 0) {
        if (rank == 0) {
            printf("Error: El tamano de la matriz (%d) debe ser divisible por el numero de procesos (%d).\n", N, size);
        }
        MPI_Finalize();
        return -1;
    }

    int filas_por_proceso = N / size;

    // Asignacion de memoria local para las porciones que manejara cada proceso
    A_local = (double *)malloc(filas_por_proceso * N * sizeof(double));
    C_local = (double *)malloc(filas_por_proceso * N * sizeof(double));
    // La matriz B se requiere completa en todos los procesos para multiplicar
    B = (double *)malloc(N * N * sizeof(double));

    // El Proceso Maestro (Rank 0) inicializa los datos completos
    if (rank == 0) {
        A = (double *)malloc(N * N * sizeof(double));
        C = (double *)malloc(N * N * sizeof(double));

        // Llenado de las matrices con valores de prueba
        for (int i = 0; i < N * N; i++) {
            A[i] = 1.0; 
            B[i] = 2.0; 
        }
        printf("Iniciando calculo hibrido MPI + OpenMP con Matriz %dx%d...\n", N, N);
        
        // Iniciar la medicion de tiempo general
        start_time = MPI_Wtime(); 
    }

    // ==========================================
    // 2. Distribucion de Datos (Memoria Distribuida - MPI)
    // ==========================================
    
    // Broadcast: Difundir una copia exacta de la matriz B a todos los procesos
    MPI_Bcast(B, N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Scatter: Dividir la matriz A y enviar un bloque de filas a cada proceso local
    MPI_Scatter(A, filas_por_proceso * N, MPI_DOUBLE, 
                A_local, filas_por_proceso * N, MPI_DOUBLE, 
                0, MPI_COMM_WORLD);

    // ==========================================
    // 3. Calculo Paralelo (Memoria Compartida - OpenMP)
    // ==========================================
    
    // Activar el paralelismo de hilos dentro de este proceso MPI
    #pragma omp parallel
    {
        // Distribuir las iteraciones del bucle externo entre los hilos OpenMP
        #pragma omp for
        for (int i = 0; i < filas_por_proceso; i++) {
            for (int j = 0; j < N; j++) {
                C_local[i * N + j] = 0.0;
                // Calculo del producto punto para la celda correspondiente
                for (int k = 0; k < N; k++) {
                    C_local[i * N + j] += A_local[i * N + k] * B[k * N + j];
                }
            }
        }
    }

    // ==========================================
    // 4. Recoleccion de Resultados (MPI)
    // ==========================================
    
    // Gather: Recolectar las submatrices calculadas (C_local) de todos los procesos
    // y ensamblarlas en orden en la matriz final C del proceso Maestro (0)
    MPI_Gather(C_local, filas_por_proceso * N, MPI_DOUBLE, 
               C, filas_por_proceso * N, MPI_DOUBLE, 
               0, MPI_COMM_WORLD);

    // ==========================================
    // 5. Finalizacion y Limpieza
    // ==========================================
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

    // Cerrar el entorno MPI correctamente
    MPI_Finalize();
    return 0;
}
