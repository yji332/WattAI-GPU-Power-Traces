/* Legacy binary layout: int32 ranks, then (relative seconds, milliwatts) doubles
 * per rank per frame. Default interval remains 5 seconds. Shared file, MPI ranks.
 */
#define _POSIX_C_SOURCE 200809L
#include <mpi.h>
#include <cuda_runtime.h>
#include <nvml.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <signal.h>
#include <math.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t interrupted = 0;
static void stop_signal(int signal_number) { (void)signal_number; interrupted = 1; }
static double wall_time(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return t.tv_sec+t.tv_nsec/1e9; }
static void fail(int rank,const char *why) { fprintf(stderr,"POWER rank %d: %s\n",rank,why);MPI_Abort(MPI_COMM_WORLD,2); }

int main(int argc,char **argv) {
    int rank,world,local_rank,count,provided;MPI_Comm local;MPI_File file;
    const char *output="power",*stop_file=NULL;double interval=5.;long limit=0;int expected=0;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_SINGLE,&provided);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&world);
    for(int i=1;i<argc;i++) {
        if(i+1>=argc)fail(rank,"Expected option value");
        if(!strcmp(argv[i],"--output"))output=argv[++i];
        else if(!strcmp(argv[i],"--stop-file"))stop_file=argv[++i];
        else if(!strcmp(argv[i],"--interval"))interval=strtod(argv[++i],NULL);
        else if(!strcmp(argv[i],"--samples"))limit=strtol(argv[++i],NULL,10);
        else if(!strcmp(argv[i],"--expected-ranks"))expected=atoi(argv[++i]);
        else fail(rank,"Unknown sampler option");
    }
    if(!isfinite(interval)||interval<=0||limit<0)fail(rank,"Invalid interval/sample limit");
    if(expected&&expected!=world)fail(rank,"MPI world size differs from expected GPU count; check srun --mpi / MPI modules");
    MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&local);
    MPI_Comm_rank(local,&local_rank);
    if(cudaGetDeviceCount(&count)!=cudaSuccess||count<1)fail(rank,"No visible CUDA devices");
    int index=count==1?0:local_rank;
    if(index>=count||cudaSetDevice(index)!=cudaSuccess)fail(rank,"Cannot map local rank to CUDA device");
    char bus[32],hostname[MPI_MAX_PROCESSOR_NAME],identity[MPI_MAX_PROCESSOR_NAME+40]={0};int host_len;
    if(cudaDeviceGetPCIBusId(bus,sizeof(bus),index)!=cudaSuccess)fail(rank,"Cannot read PCI bus ID");
    MPI_Get_processor_name(hostname,&host_len);snprintf(identity,sizeof(identity),"%s/%s",hostname,bus);
    char *all=rank==0?calloc((size_t)world,sizeof(identity)):NULL;
    MPI_Gather(identity,sizeof(identity),MPI_CHAR,all,sizeof(identity),MPI_CHAR,0,MPI_COMM_WORLD);
    if(rank==0) {
        for(int i=0;i<world;i++)for(int j=0;j<i;j++)
            if(!strcmp(all+i*sizeof(identity),all+j*sizeof(identity)))fail(rank,"Multiple sampler ranks mapped to the same physical GPU");
        for(int i=0;i<world;i++)fprintf(stderr,"POWER_DEVICE rank=%d %s\n",i,all+i*sizeof(identity));
        free(all);
    }
    if(nvmlInit()!=NVML_SUCCESS)fail(rank,"NVML initialization failed");
    nvmlDevice_t device;
    if(nvmlDeviceGetHandleByPciBusId(bus,&device)!=NVML_SUCCESS)fail(rank,"NVML PCI mapping failed");
    signal(SIGTERM,stop_signal);signal(SIGINT,stop_signal);
    if(MPI_File_open(MPI_COMM_WORLD,(char*)output,MPI_MODE_CREATE|MPI_MODE_WRONLY,MPI_INFO_NULL,&file)!=MPI_SUCCESS)fail(rank,"Cannot open power output");
    MPI_File_set_size(file,0);
    if(rank==0) { int32_t header=world;MPI_File_write_at(file,0,&header,1,MPI_INT,MPI_STATUS_IGNORE); }
    MPI_Barrier(MPI_COMM_WORLD);double begin=MPI_Wtime();
    if(rank==0)fprintf(stderr,"SAMPLER_START_UNIX %.9f ranks=%d interval=%.6f\n",wall_time(),world,interval);
    long frame=0;
    for(;;) {
        unsigned int power;
        if(nvmlDeviceGetPowerUsage(device,&power)!=NVML_SUCCESS)fail(rank,"NVML power read failed");
        double sample[2]={MPI_Wtime()-begin,(double)power};
        MPI_Offset offset=sizeof(int32_t)+((MPI_Offset)frame*world+rank)*2*sizeof(double);
        if(MPI_File_write_at(file,offset,sample,2,MPI_DOUBLE,MPI_STATUS_IGNORE)!=MPI_SUCCESS)fail(rank,"Power frame write failed");
        frame++;MPI_Barrier(MPI_COMM_WORLD);
        if(limit&&frame>=limit)break;
        double deadline=begin+frame*interval;
        while(MPI_Wtime()<deadline&&!interrupted&&!(stop_file&&access(stop_file,F_OK)==0)) {
            double left=deadline-MPI_Wtime();double pause=left<.2?left:.2;
            if(pause<=0)break;
            struct timespec sleep_time={(time_t)pause,(long)((pause-floor(pause))*1e9)};nanosleep(&sleep_time,NULL);
        }
        int requested=interrupted||(stop_file&&access(stop_file,F_OK)==0),any;
        MPI_Allreduce(&requested,&any,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
        if(any)break;
    }
    MPI_File_sync(file);MPI_File_close(&file);nvmlShutdown();MPI_Comm_free(&local);
    if(rank==0)fprintf(stderr,"SAMPLER_DONE frames=%ld\n",frame);
    MPI_Finalize();return 0;
}
