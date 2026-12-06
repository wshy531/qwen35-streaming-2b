#include <cblas.h>
#include <map>
#include <set>

struct Grid { int x,y; std::vector<float> values; };

static std::vector<int> hot_dtd(const float* emb,int width,int channels,int n,int nx,int ny,
                                const char* manifest,const std::string& role) {
    static thread_local std::map<std::string,Grid> grids;
    const auto raw=role.substr(4,64), before=role.substr(69);
    std::set<std::string> live;
    std::ifstream in(manifest);
    std::string key,value;
    while(in>>key>>value) if(value.rfind("hot:",0)==0) live.insert(value.substr(4,64));
    for(auto it=grids.begin();it!=grids.end();) {
        if (!live.count(it->first)) it=grids.erase(it); else ++it;
    }
    std::vector<int> keep;
    if(before!="-") {
        auto it=grids.find(before);
        if(it==grids.end() || it->second.x!=nx || it->second.y!=ny ||
           it->second.values.size()!=size_t(n)*channels) {
            std::fprintf(stderr,"DTD_REFERENCE_MISSING %s %s\n",raw.c_str(),before.c_str());std::abort();
        }
        float minimum=2.f;
        int least=0;
        for(int i=0;i<n;i++) {
            const float *a=emb+size_t(i)*width,*b=it->second.values.data()+size_t(i)*channels;
            float an=cblas_snrm2(channels,a,1),bn=cblas_snrm2(channels,b,1);
            float sim=(an<=1e-12f && bn<=1e-12f)?1.f:cblas_sdot(channels,a,1,b,1)/(std::max(1e-12f,an)*std::max(1e-12f,bn));
            if(sim<=0.7f) keep.push_back(i);
            if(sim<minimum){minimum=sim;least=i;}
        }
        if(keep.empty()) keep.push_back(least);
    }
    auto& current=grids[raw];
    current.x=nx;current.y=ny;current.values.resize(size_t(n)*channels);
    for(int i=0;i<n;i++) std::copy_n(emb+size_t(i)*width,channels,current.values.data()+size_t(i)*channels);
    std::fprintf(stderr,"DTD_GRID %s %s %zu %zu\n",raw.c_str(),before.c_str(),grids.size(),current.values.size()*sizeof(float));
    return keep;
}
