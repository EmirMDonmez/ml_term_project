// DYLD interposer: log/override thread-count queries made by libneedle.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#define DYLD_INTERPOSE(_replacement,_replacee) \
   __attribute__((used)) static struct{ const void* replacement; const void* replacee; } _interpose_##_replacee \
            __attribute__ ((section ("__DATA,__interpose"))) = { (const void*)(unsigned long)&_replacement, (const void*)(unsigned long)&_replacee };
extern unsigned _ZNSt3__16thread20hardware_concurrencyEv(void);
static int nthr(void){ const char*e=getenv("NEEDLE_FAKE_NCPU"); return e?atoi(e):0; }
static int logon(void){ return getenv("NEEDLE_FAKE_LOG")!=NULL; }
unsigned my_hc(void){ unsigned r=_ZNSt3__16thread20hardware_concurrencyEv(); int n=nthr(); if(logon()) fprintf(stderr,"[ip] hardware_concurrency real=%u fake=%d\n",r,n); return n>0?(unsigned)n:r; }
int my_sysctlbyname(const char*name, void*oldp, size_t*oldlenp, void*newp, size_t newlen){
  int rc=sysctlbyname(name,oldp,oldlenp,newp,newlen);
  int n=nthr();
  if(logon()) fprintf(stderr,"[ip] sysctlbyname(%s) rc=%d val=%d\n",name,rc,(oldp&&oldlenp&&*oldlenp>=4)?*(int*)oldp:-1);
  if(n>0 && rc==0 && oldp && oldlenp && *oldlenp==sizeof(int) && name && (strstr(name,"cpu")||strstr(name,"perflevel"))) {
     if(strstr(name,"cpu")) *(int*)oldp = n;
  }
  return rc;
}
DYLD_INTERPOSE(my_hc, _ZNSt3__16thread20hardware_concurrencyEv)
DYLD_INTERPOSE(my_sysctlbyname, sysctlbyname)
