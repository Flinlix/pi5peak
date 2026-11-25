// v0 baseline: llama.cpp with conversation-style KV reuse, measuring time to first sentence.
// Usage: llama_ttfs model.gguf bench/conversation.txt [threads_decode] [threads_batch] [max_reply]
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
static double now_ms(){ return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static const llama_vocab *V;
static std::vector<llama_token> tok(const std::string&s,bool special){ std::vector<llama_token> t(s.size()+16); int n=llama_tokenize(V,s.c_str(),s.size(),t.data(),t.size(),false,special); t.resize(n); return t; }
static std::string piece(llama_token t){ char b[256]; int n=llama_token_to_piece(V,t,b,sizeof b,0,false); return std::string(b,std::max(n,0)); }
int main(int argc,char**argv){
  const char*mp=argv[1]; int td=argc>3?atoi(argv[3]):2, tb=argc>4?atoi(argv[4]):4, maxr=argc>5?atoi(argv[5]):48;
  llama_backend_init(); llama_log_set([](ggml_log_level,const char*,void*){},nullptr);
  auto mparams=llama_model_default_params(); llama_model*m=llama_model_load_from_file(mp,mparams); V=llama_model_get_vocab(m);
  auto cp=llama_context_default_params(); cp.n_ctx=4096; cp.n_batch=512; cp.n_threads=td; cp.n_threads_batch=tb; cp.swa_full=true;
  llama_context*ctx=llama_init_from_model(m,cp);
  std::ifstream f(argv[2]); std::string line, sys; std::vector<std::string> qs;
  while(std::getline(f,line)){ if(line.rfind("#system ",0)==0) sys=line.substr(8); else if(!line.empty()) qs.push_back(line);}
  int pos=0; auto decode=[&](const std::vector<llama_token>&t,bool logits_last){ for(size_t i=0;i<t.size();i+=512){ size_t n=std::min<size_t>(512,t.size()-i); llama_batch b=llama_batch_init(n,0,1); for(size_t j=0;j<n;j++){ b.token[j]=t[i+j]; b.pos[j]=pos++; b.n_seq_id[j]=1; b.seq_id[j][0]=0; b.logits[j]= logits_last && i+j==t.size()-1; } b.n_tokens=n; if(llama_decode(ctx,b)) {fprintf(stderr,"decode fail\n"); exit(1);} llama_batch_free(b);} };
  auto argmax=[&](){ const float*l=llama_get_logits_ith(ctx,-1); int n=llama_vocab_n_tokens(V); return (llama_token)(std::max_element(l,l+n)-l); };
  // warm-up
  decode(tok("<bos>Hi",true),true); llama_memory_seq_rm(llama_get_memory(ctx),0,-1,-1); pos=0;
  decode(tok("<bos><|turn>system\n"+sys+"<turn|>\n<|turn>user\n",true),false); // pre-decoded prefix
  std::vector<double> ttfs, ttft; printf("turn\tq_tok\tprefill_ms\tttft_ms\tttfs_ms\tfirst_sent_tok\tms_per_tok\treply\n");
  for(size_t qi=0;qi<qs.size();qi++){
    auto qt=tok(qs[qi]+"<turn|>\n<|turn>model\n",true);
    double t0=now_ms(); decode(qt,true); llama_token t=argmax(); double t1=now_ms();
    std::string reply; double tfs=-1; int nfs=0; int n=0; std::vector<llama_token> gen;
    while(true){ if(t==106||t==1||t==50) break; gen.push_back(t); std::string p=piece(t); reply+=p; n++;
      if(tfs<0 && reply.find_first_not_of(" \n")!=std::string::npos && (p.find_first_of(".!?\n")!=std::string::npos)){ tfs=now_ms()-t0; nfs=n; }
      if(n>=maxr) break; decode({t},true); t=argmax(); }
    double t2=now_ms(); if(tfs<0){tfs=t2-t0; nfs=n;}
    // close turn and pre-decode next prefix (not timed, as in the reference library)
    std::vector<llama_token> tail; if(t==106) tail={106}; else tail={106}; auto rest=tok("\n<|turn>user\n",true); tail.insert(tail.end(),rest.begin(),rest.end());
    if(!(t==106)) {} decode(tail,false);
    for(auto&c:reply) if(c=='\n') c=' ';
    printf("%zu\t%zu\t%.0f\t%.0f\t%.0f\t%d\t%.1f\t%s\n",qi,qt.size(),t1-t0,t1-t0,tfs,nfs,n>1?(t2-t1)/(n-1):0.0,reply.c_str()); fflush(stdout);
    ttfs.push_back(tfs); ttft.push_back(t1-t0);
  }
  std::sort(ttfs.begin(),ttfs.end()); std::sort(ttft.begin(),ttft.end());
  printf("MEDIAN ttft %.0f ms  ttfs %.0f ms  (pos %d)\n",ttft[ttft.size()/2],ttfs[ttfs.size()/2],pos);
}
