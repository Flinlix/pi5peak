// Memory read bandwidth probe: each thread streams its own slice of a large buffer.
#define _GNU_SOURCE
#include <arm_neon.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static size_t N; static uint8_t *buf; static int T;
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void *run(void *a){ long id=(long)a; cpu_set_t s;CPU_ZERO(&s);CPU_SET(id,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s);
  size_t per=N/T; const uint8_t *p=buf+per*id; uint32x4_t acc=vdupq_n_u32(0), acc2=acc;
  for(int r=0;r<5;r++) for(size_t i=0;i<per;i+=64){ uint8x16x4_t v=vld1q_u8_x4(p+i); acc=vpadalq_u16(acc,vpaddlq_u8(veorq_u8(v.val[0],v.val[1]))); acc2=vpadalq_u16(acc2,vpaddlq_u8(veorq_u8(v.val[2],v.val[3])));}
  return (void*)(uintptr_t)(vaddvq_u32(acc)+vaddvq_u32(acc2)); }
int main(int c,char**v){ N=(size_t)1<<30; buf=aligned_alloc(1<<16,N); memset(buf,1,N);
  for(T=1;T<=4;T++){ pthread_t th[4]; double t0=now(); for(long i=0;i<T;i++)pthread_create(&th[i],0,run,(void*)i); for(int i=0;i<T;i++)pthread_join(th[i],0); double dt=now()-t0; printf("threads %d: %.2f GB/s\n",T,5.0*N/dt/1e9);} }
