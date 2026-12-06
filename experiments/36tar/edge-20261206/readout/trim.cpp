#include "mtmd-helper.h"
#include "llama.h"
#include "llama-ext.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>
#ifdef WITH_HOT_DTD
#include "hot_dtd.inc"
#endif
#ifdef WITH_TOME
#include "tome.inc"
#endif
#ifdef WITH_DART
#include "dart.inc"
#endif
#ifdef WITH_DIVPRUNE
#include "divprune.inc"
#endif
#if defined(WITH_DIVPRUNE) || defined(WITH_DTD)
#include "change.inc"
#endif

// In each consecutive group of four rows, drop the row most similar to a
// retained neighbour. Sample channels of the main projection for selection,
// then send the entire original row, including all DeepStack features.
static int redundant(const float *rows, int width, int channels) {
    float norm[4] = {}, dot[3] = {};
    for (int j = 0; j < channels; j += 16) {
        for (int i = 0; i < 4; ++i) {
            float x = rows[i*width+j];
            norm[i] += x*x;
            if (i < 3) dot[i] += x*rows[(i+1)*width+j];
        }
    }
    for (int i = 0; i < 3; ++i)
        dot[i] /= std::sqrt(std::max(1e-20f, norm[i]*norm[i+1]));
    return 1 + int(std::max_element(dot,dot+3)-dot);
}

extern "C" int32_t mtmd_helper_decode_image_chunk(mtmd_context *ctx, llama_context *llm,
        const mtmd_input_chunk *chunk, float *emb, llama_pos pos, llama_seq_id seq,
        int32_t batch, llama_pos *next, mtmd_helper_post_decode_callback cb, void *user) {
    static auto original = reinterpret_cast<decltype(&mtmd_helper_decode_image_chunk)>(
        dlsym(RTLD_NEXT,"mtmd_helper_decode_image_chunk"));
    if (!original) std::abort();
    const std::string id = mtmd_input_chunk_get_id(chunk);
    const char *manifest = std::getenv("QWEN_TRIM_MANIFEST");
    std::ifstream roles(manifest ? manifest : "");
    std::string key, mode;
    while (roles >> key >> mode && key != id) {}
    if (key != id)
        return original(ctx,llm,chunk,emb,pos,seq,batch,next,cb,user);
#ifdef WITH_HOT_DTD
    if(mode=="observe") {
        std::fprintf(stderr,"DTD_FULL %s\n",id.c_str());
        return original(ctx,llm,chunk,emb,pos,seq,batch,next,cb,user);
    }
#endif
    const auto *image = mtmd_input_chunk_get_tokens_image(chunk);
    const auto *model = llama_get_model(llm);
    const int width = llama_model_n_embd_inp(model), channels = llama_model_n_embd(model);
    const int total = int(mtmd_input_chunk_get_n_tokens(chunk));
    if (!image || !mtmd_decode_use_mrope(ctx) || mtmd_decode_use_non_causal(ctx,chunk)
        || total > batch || channels <= 0 || width < channels) return -1;
    std::vector<int> keep;
#ifdef WITH_HOT_DTD
    if (mode.rfind("hot:",0)==0) {
        keep=hot_dtd(emb,width,channels,total,mtmd_image_tokens_get_nx(image),mtmd_image_tokens_get_ny(image),manifest,mode);
        if (keep.empty()) return original(ctx,llm,chunk,emb,pos,seq,batch,next,cb,user);
    } else
#endif
#if defined(WITH_HOT_DTD) && defined(WITH_TOME)
#error Build hot DTD in an independent library
#endif
#ifdef WITH_TOME
    std::vector<float> merged;
#endif
#ifdef WITH_DART
    if (mode=="dart") keep=dart_keep(emb,width,channels,total);
    else
#endif
#ifdef WITH_TOME
    if (mode=="tome_merge" || mode=="tome_drop") {
        keep=tome_rows(emb,width,channels,total,mode=="tome_merge",merged);
        if (!merged.empty()) emb=merged.data();
    } else
#endif
#if defined(WITH_DIVPRUNE) || defined(WITH_DTD)
    if (mode.rfind("watch_",0)==0 || mode.rfind("change_",0)==0 || mode.rfind("dtd_",0)==0) {
        bool absolute=mode.rfind("dtd_",0)==0;
        bool prune=mode[0]=='c' || absolute;
        int index=std::stoi(mode.substr(mode.find('_')+1));
        keep=change_rows(emb,width,channels,total,mtmd_image_tokens_get_nx(image),mtmd_image_tokens_get_ny(image),index,prune,absolute);
        if (!prune) return original(ctx,llm,chunk,emb,pos,seq,batch,next,cb,user);
    }
#ifdef WITH_DIVPRUNE
    else if (mode=="divprune") keep=diverse_rows(emb,width,channels,total);
#endif
    else
#endif
    if (mode!="uniform" && mode!="representative") return -1;
    else
    for (int begin=0; begin<total; begin+=4) {
        const int end = std::min(total,begin+4);
        int skip = -1;
        if (end-begin==4)
            skip = begin + (mode=="uniform" ? 3 : redundant(emb+size_t(begin)*width,width,channels));
        for (int i=begin;i<end;++i) if(i!=skip) keep.push_back(i);
    }
    llama_batch_ext *physical = llama_batch_ext_init(llm);
    const int n = int(keep.size());
    std::vector<float> selected;
    selected.reserve(size_t(n)*width);
    std::vector<llama_pos> coords(4*n);
    for (int j=0;j<n;++j) {
        const int i=keep[j];
        auto p=mtmd_image_tokens_get_decoder_pos(image,pos,i);
        llama_pos positions[]={llama_pos(p.t),llama_pos(p.y),llama_pos(p.x),llama_pos(p.z)};
        float *row = emb+size_t(i)*width;
        const int idx=llama_batch_ext_add_embd(physical,seq,{row,1,size_t(width)});
        if (idx!=j) std::abort();
        llama_batch_ext_set_pos(physical,idx,positions);
        if (cb) {
            selected.insert(selected.end(),row,row+width);
            for (int axis=0;axis<4;++axis) coords[axis*n+j]=positions[axis];
        }
    }
    int rc=llama_process(llm,LLAMA_PROCESS_TYPE_DECODE,physical);
    if (!rc && cb) {
        const mtmd_helper_embd_batch v={n,selected.data(),width,coords.data(),4,seq};
        rc=cb(&v,user);
    }
    llama_batch_ext_free(physical);
    *next=pos+mtmd_input_chunk_get_n_pos(chunk);
    std::fprintf(stderr,"PHYSICAL_TRIM %s %d %d %d\n",id.c_str(),total,n,rc);
    return rc;
}
