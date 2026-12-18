// Equivalent frozen W4 proposal order and JR integer-risk acceptance.
// All graph arithmetic is integral. No random draw, floating score, or fast-math.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <omp.h>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
using I=long long; using U=uint64_t; using V=uint32_t;
static thread_local std::string error;
static U mix(U x,U seed=0){x+=seed+0x9E3779B97F4A7C15ULL;x=(x^(x>>30))*0xBF58476D1CE4E5B9ULL;x=(x^(x>>27))*0x94D049BB133111EBULL;return x^(x>>31);}
static U key(V a,V b){if(a>b)std::swap(a,b);return (U(a)<<32)|b;}
// Fixed-load open addressing, backward-shift deletion: no accumulating tombstones.
struct EdgeMap {
 std::vector<U> k;std::vector<size_t> ids;size_t mask;
 explicit EdgeMap(size_t m){size_t c=16;while(c<m*2+1)c*=2;k.assign(c,0);ids.resize(c);mask=c-1;}
 bool has(U x)const{size_t p=mix(x)&mask;while(k[p]){if(k[p]==x)return true;p=(p+1)&mask;}return false;}
 size_t index(U x)const{size_t p=mix(x)&mask;while(k[p]){if(k[p]==x)return ids[p];p=(p+1)&mask;}throw std::runtime_error("edge index missing");}
 void set_index(U x,size_t id){size_t p=mix(x)&mask;while(k[p]){if(k[p]==x){ids[p]=id;return;}p=(p+1)&mask;}throw std::runtime_error("edge index missing");}
 void add(U x,size_t id){if(!x)throw std::runtime_error("zero edge key");size_t p=mix(x)&mask;while(k[p]){if(k[p]==x)throw std::runtime_error("duplicate edge");p=(p+1)&mask;}k[p]=x;ids[p]=id;}
 void erase(U x){size_t p=mix(x)&mask;while(k[p]&&k[p]!=x)p=(p+1)&mask;if(!k[p])throw std::runtime_error("missing removed edge");size_t hole=p;
  for(p=(p+1)&mask;k[p];p=(p+1)&mask){size_t h=mix(k[p])&mask;if(((hole-h)&mask)<((p-h)&mask)){k[hole]=k[p];ids[hole]=ids[p];hole=p;}}k[hole]=0;}
};
// Arbitrary precision nonnegative integers, little-endian 64-bit limbs.
// Needed because frozen exact-risk slopes can exceed machine integer ranges.
struct Nat {
 std::vector<U> x;
 Nat(U a=0){if(a)x.push_back(a);}
 void trim(){while(!x.empty()&&!x.back())x.pop_back();}
 int cmp(const Nat& b)const{if(x.size()!=b.x.size())return x.size()<b.x.size()?-1:1;for(size_t i=x.size();i-->0;)if(x[i]!=b.x[i])return x[i]<b.x[i]?-1:1;return 0;}
 Nat mul(U a)const{Nat o;if(!a)return o;o.x.resize(x.size());U c=0;for(size_t i=0;i<x.size();++i){unsigned __int128 v=(unsigned __int128)x[i]*a+c;o.x[i]=(U)v;c=(U)(v>>64);}if(c)o.x.push_back(c);return o;}
 void add(U a){size_t i=0;while(a){if(i==x.size())x.push_back(0);U old=x[i];x[i]+=a;a=x[i]<old;++i;}}
 static Nat parse(const char* s){Nat o;for(;*s;++s){if(*s<'0'||*s>'9')throw std::runtime_error("invalid exact risk integer");o=o.mul(10);o.add(*s-'0');}return o;}
 Nat sub(const Nat& b)const{if(cmp(b)<0)throw std::runtime_error("negative natural subtraction");Nat o;o.x.resize(x.size());U carry=0;for(size_t i=0;i<x.size();++i){U q=i<b.x.size()?b.x[i]:0;U v=x[i]-q;U c1=x[i]<q;U w=v-carry;U c2=v<carry;o.x[i]=w;carry=c1|c2;}if(carry)throw std::runtime_error("integer borrow");o.trim();return o;}
};
struct Signed {
 int sign;Nat mag;
 Signed(const Nat& a,const Nat& b){int c=a.cmp(b);sign=c;mag=c>=0?a.sub(b):b.sub(a);}
 int cmp(const Signed& b)const{if(sign!=b.sign)return sign<b.sign?-1:1;return sign<0?-mag.cmp(b.mag):mag.cmp(b.mag);}
};
struct Stats {I attempted=0,accepted=0,gain=0,open_wedges=0,scanned=0,nonpositive=0,overshoot=0,kinds[5]={0,0,0,0,0},valid=0,reject_hard=0,reject_risk=0,cross=0,current=0;double seconds=0;};
using Progress=void(*)(I,I,I,const I*);
struct Policy {
 bool risk;I lo,hi,bandlo,bandhi,target;
 Nat a,b,den,offsetT,offsetC;
 bool additive=false;
 Signed current_num;
 // The old wire format is one integer. Additive policies also send two offsets.
 Signed initialize(const char* dd,I t) {
  const std::string wire(dd);
  auto split=wire.find(',');
  den=Nat::parse(wire.substr(0,split).c_str());
  if(split!=std::string::npos){
   auto last=wire.find(',',split+1);
   if(last==std::string::npos)throw std::runtime_error("missing additive offset");
   offsetT=Nat::parse(wire.substr(split+1,last-split-1).c_str());
   offsetC=Nat::parse(wire.substr(last+1).c_str());
   additive=true;
  }
  return number(t);
 }
 Policy(bool r,I l,I h,I bl,I bh,I t,const char* aa,const char* bb,const char* dd,I current)
  :risk(r),lo(l),hi(h),bandlo(bl),bandhi(bh),target(t),
   a(Nat::parse(aa)),b(Nat::parse(bb)),current_num(initialize(dd,current)){}
 Signed number(I t)const{
  if(t<0)throw std::runtime_error("negative triangle count");
  Nat x=a.mul((U)t),y=b.mul((U)t);
  if(additive){
   Signed T(x,offsetT),C(y,offsetC),down(den,x.cmp(y)<0?x:y);
   const Signed& up=T.cmp(C)>=0?T:C;
   return up.cmp(down)>=0?up:down;
  }
  Signed l(x,den),r(den,y);
  return l.cmp(r)>=0?l:r;
 }
 bool hit(I t)const{return risk?bandlo<=t&&t<=bandhi:lo<=t&&t<=hi;}
 bool allow(I old,I next,int direction,Stats& s){
  if(risk){++s.valid;if(next<lo||next>hi){++s.reject_hard;return false;}if(next==old||number(next).cmp(current_num)>=0){++s.reject_risk;return false;}return true;}
  I delta=next-old;if((direction>0&&delta<=0)||(direction<0&&delta>=0)){++s.nonpositive;return false;}
  if((direction>0&&next>hi)||(direction<0&&next<lo)){++s.overshoot;return false;}return true;
 }
 void committed(I old,I next,Stats& s){if(risk){if((old<target&&next>target)||(old>target&&next<target))++s.cross;current_num=number(next);}}
};
struct Graph {
 I* edges;V n;size_t m;int threads;EdgeMap map;
 std::vector<size_t> off;std::vector<V> deg,len,neighbor;std::vector<size_t> incident,pos0,pos1;
 std::vector<U> version,ckey,cva,cvb;std::vector<I> supports;U epoch=0,full_epoch=~U(0);I full_tri=0;
 std::vector<I> ledger;
 std::vector<I> ohb_group;
 std::vector<double> ohb_residual;
 int ohb_k=0;
 std::array<I,4> ohb_passes{};
 I block(V u,V v) const {
   int a=(int)ohb_group[u], b=(int)ohb_group[v];
   if(a>b)std::swap(a,b);
   return I(a)*ohb_k-I(a)*(I(a)+1)/2+b;
 }
 bool same_group(V a,V b) const { return !ohb_k || ohb_group[a]==ohb_group[b]; }
 void set_blocks(const I* labels,int k,const double* q) {
   if(k<1||k>n)throw std::invalid_argument("OHB block dimension");
   ohb_group.assign(labels,labels+n);ohb_k=k;
   for(I c:ohb_group)if(c<0||c>=k)throw std::invalid_argument("OHB block label");
   ohb_residual.assign(q,q+I(k)*(I(k)+1)/2);
   for(size_t i=0;i<m;++i)--ohb_residual[block((V)edges[2*i],(V)edges[2*i+1])];
 }
 double block_gain(V a,V u,V b,V v,V x,V y,V z,V w) const {
   if(!ohb_k)return 0.;
   std::array<I,4> keys={block(a,u),block(b,v),block(x,y),block(z,w)};
   int changes[4]={-1,-1,1,1};
   for(int i=0;i<4;++i)for(int j=0;j<i;++j)if(keys[i]==keys[j]){
     changes[j]+=changes[i];changes[i]=0;break;
   }
   double result=0.;
   for(int i=0;i<4;++i)if(changes[i])
     result+=changes[i]*(ohb_residual[keys[i]]-.5*changes[i]);
   return result;
 }
 Graph(I* e,V nn,size_t mm,int th):edges(e),n(nn),m(mm),threads(th),map(mm),off(nn+1,0),deg(nn,0),len(nn,0),pos0(mm),pos1(mm),version(nn,0),ckey(mm,0),cva(mm,0),cvb(mm,0),supports(mm,0){
  if(nn>=0x80000000U)throw std::runtime_error("vertex domain too large");
  for(size_t i=0;i<m;++i){I a=e[2*i],b=e[2*i+1];if(a<0||a>=b||b>=nn)throw std::runtime_error("noncanonical edge");++deg[a];++deg[b];map.add(key((V)a,(V)b),i);}
  unsigned __int128 W=0;for(V u=0;u<n;++u){off[u+1]=off[u]+deg[u];W+=(unsigned __int128)deg[u]*(deg[u]-I(1))/2;}
  if(W>(U)std::numeric_limits<I>::max())throw std::runtime_error("original int64 wedge domain exceeded");
  neighbor.resize(2*m);incident.resize(2*m);reindex();
 }
 void reindex(){std::fill(len.begin(),len.end(),0);for(size_t i=0;i<m;++i){V a=(V)edges[2*i],b=(V)edges[2*i+1];size_t p=off[a]+len[a]++,q=off[b]+len[b]++;neighbor[p]=b;neighbor[q]=a;incident[p]=incident[q]=i;pos0[i]=p;pos1[i]=q;}if(len!=deg)throw std::runtime_error("degree state changed");}
 void bind(I* e,size_t mm){if(mm!=m)throw std::runtime_error("graph size changed at bind");triangles();std::vector<I> remapped(m);for(size_t i=0;i<m;++i){I a=e[2*i],b=e[2*i+1];if(a<0||a>=b||b>=n||!map.has(key((V)a,(V)b)))throw std::runtime_error("graph state differs at bind");if(i&&std::tie(e[2*i-2],e[2*i-1])>=std::tie(e[2*i],e[2*i+1]))throw std::runtime_error("bind input not uniquely canonical");remapped[i]=supports[map.index(key((V)a,(V)b))];}
  edges=e;reindex();supports.swap(remapped);for(size_t i=0;i<m;++i){V a=(V)e[2*i],b=(V)e[2*i+1];U k=key(a,b);map.set_index(k,i);ckey[i]=k;cva[i]=version[a];cvb[i]=version[b];} // Same topology and exact verified counts, newly canonical edge indices.
 }
 bool has(V a,V b)const{return a!=b&&map.has(key(a,b));}
 I common(V a,V b)const{if(len[a]>len[b])std::swap(a,b);I c=0;for(size_t p=off[a];p<off[a]+len[a];++p)c+=has(neighbor[p],b);return c;}
 I support(size_t i){V a=(V)edges[2*i],b=(V)edges[2*i+1];U k=key(a,b);if(ckey[i]==k&&cva[i]==version[a]&&cvb[i]==version[b])return supports[i];I s=common(a,b);ckey[i]=k;cva[i]=version[a];cvb[i]=version[b];supports[i]=s;return s;}
 I triangles(){if(full_epoch==epoch)return full_tri;I total=0;
  #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:total)
  for(I i=0;i<(I)m;++i)total+=support((size_t)i);
  if(total%3)throw std::runtime_error("triangle incidence remainder");full_tri=total/3;full_epoch=epoch;return full_tri;}
 V other(size_t i,V u)const{V a=(V)edges[2*i],b=(V)edges[2*i+1];return a==u?b:b==u?a:n;}
 void remove_neighbor(V a,size_t edgeid){size_t p=(V)edges[2*edgeid]==a?pos0[edgeid]:pos1[edgeid];size_t last=off[a]+--len[a];if(p!=last){neighbor[p]=neighbor[last];size_t j=incident[last];incident[p]=j;if((V)edges[2*j]==a)pos0[j]=p;else pos1[j]=p;}}
 void add_neighbor(V a,V b,size_t edgeid){size_t p=off[a]+len[a]++;if(len[a]>deg[a])throw std::runtime_error("neighbor capacity");neighbor[p]=b;incident[p]=edgeid;if((V)edges[2*edgeid]==a)pos0[edgeid]=p;else pos1[edgeid]=p;}
 I delta(size_t first,size_t second,V a,V u,V b,V v,V x,V y,V z,V w,bool& valid,I known_first_common=-1){
  valid=false;
  if(ohb_k&&((deg[x]==1&&deg[y]==1)||(deg[z]==1&&deg[w]==1)))return 0;
  if(first==second||a==u||a==b||a==v||u==b||u==v||b==v)return 0;
  if(other(first,a)!=u||other(second,b)!=v||x==y||z==w||key(x,y)==key(z,w)||has(x,y)||has(z,w))return 0;
  std::array<V,4> ids={a,u,b,v};auto partner=[&](V t){if(t==a)return u;if(t==u)return a;if(t==b)return v;if(t==v)return b;throw std::runtime_error("nonmatching swap");};
  auto new_support=[&](V s,V t){return (s==x&&t==y&&known_first_common>=0?known_first_common:common(s,t))-I(has(partner(s),t))-I(has(partner(t),s));};
  I d=-support(first)-support(second)+new_support(x,y)+new_support(z,w);valid=true;return d;
 }
 void commit(size_t first,size_t second,V a,V u,V b,V v,V x,V y,V z,V w,I d,std::ofstream* trace,bool saveledger){
  if(ohb_k){
    ++ohb_residual[block(a,u)];++ohb_residual[block(b,v)];
    --ohb_residual[block(x,y)];--ohb_residual[block(z,w)];
  }
  remove_neighbor(a,first);remove_neighbor(u,first);remove_neighbor(b,second);remove_neighbor(v,second);map.erase(key(a,u));map.erase(key(b,v));
  edges[2*first]=std::min(x,y);edges[2*first+1]=std::max(x,y);edges[2*second]=std::min(z,w);edges[2*second+1]=std::max(z,w);map.add(key(x,y),first);map.add(key(z,w),second);
  add_neighbor(x,y,first);add_neighbor(y,x,first);add_neighbor(z,w,second);add_neighbor(w,z,second);++version[a];++version[u];++version[b];++version[v];++epoch;
  I record[9]={a,u,b,v,x,y,z,w,d};if(saveledger)ledger.insert(ledger.end(),record,record+9);if(trace&&*trace)trace->write(reinterpret_cast<char*>(record),sizeof(record));
 }
 Stats increase(I current,I low,I high,I sweep,Policy& policy,Progress progress,std::ofstream* trace){
  const auto started = std::chrono::steady_clock::now();
  Stats stats;
  ohb_passes.fill(0);
  const U seed = 1517938221ULL + U(sweep)*0x9E3779B1ULL;
  std::vector<std::pair<U,V>> pivots;
  for(V node=0; node<n; ++node) if(deg[node]>=2)
   pivots.emplace_back(mix(node,seed^0xA24BAED4963EE407ULL),node);
  std::sort(pivots.begin(),pivots.end());
  std::vector<std::array<I,4>> donors(n);
  struct Candidate {
   double block_loss;
   I leaves, low_degree, support;
   size_t first, second;
   V u, v;
  };
  std::vector<std::pair<U,V>> neighbors;
  std::vector<std::pair<V,V>> pairs;
  for(int pass=0; pass<2 && !policy.hit(current); ++pass){
   if(pass==1 && ohb_passes[0]>0)break;
   const bool protect = pass==0;
   ++ohb_passes[2+pass];
   triangles();
   #pragma omp parallel for num_threads(threads) schedule(static)
   for(I node=0; node<(I)n; ++node){
    std::array<std::pair<I,I>,4> best;
    best.fill({std::numeric_limits<I>::max(),-1});
    for(size_t p=off[node];p<off[node]+len[node];++p){
     const size_t edge=incident[p];
     const V other_node=neighbor[p];
     const bool same=same_group((V)node,other_node);
     const I tier=len[other_node]==1 ? 4+I(!same) : 2*I(!same)+I(len[other_node]==2);
     const std::pair<I,I> rank{tier*I(n+1)+supports[edge],I(edge)};
     if(rank>=best.back())continue;
     int j=3;
     while(j && rank<best[j-1]){best[j]=best[j-1];--j;}
     best[j]=rank;
    }
    for(int j=0;j<4;++j)donors[node][j]=best[j].second;
   }
   for(size_t position=0;position<pivots.size() && !policy.hit(current);++position){
    const V pivot=pivots[position].second;
    const U ns=seed^(U(pivot+1)*0xD6E8FEB86659FD93ULL);
    neighbors.clear();
    neighbors.reserve(len[pivot]);
    for(size_t p=off[pivot];p<off[pivot]+len[pivot];++p){
     const V vertex=neighbor[p];
     if(!protect || same_group(pivot,vertex))neighbors.emplace_back(mix(vertex,ns),vertex);
    }
    std::sort(neighbors.begin(),neighbors.end());
    pairs.clear();
    if(ohb_k){
     std::vector<V> waiting(ohb_k,n);
     for(const auto& entry:neighbors){
      const V vertex=entry.second;
      V& first=waiting[ohb_group[vertex]];
      if(first==n)first=vertex;
      else{pairs.emplace_back(first,vertex);first=n;}
     }
    }
    if(!protect || !ohb_k)
     for(size_t j=0;j+1<neighbors.size();j+=2)
      pairs.emplace_back(neighbors[j].second,neighbors[j+1].second);
    for(const auto& pair:pairs){
     if(policy.hit(current))break;
     const auto [a,b]=pair;
     if(!has(pivot,a)||!has(pivot,b)||has(a,b))continue;
     ++stats.open_wedges;
     std::array<Candidate,16> candidates;
     size_t count=0;
     for(I fi:donors[a]){
      if(fi<0)continue;
      const size_t first=size_t(fi);
      const V u=other(first,a);
      if(u==n||u==pivot||u==b)continue;
      for(I se:donors[b]){
       ++stats.scanned;
       if(se<0||size_t(se)==first)continue;
       const size_t second=size_t(se);
       const V v=other(second,b);
       if(v==n||v==pivot||a==u||a==b||a==v||u==b||u==v||b==v||has(u,v))continue;
       const V du=deg[u],dv=deg[v];
       if(du==1 && dv==1)continue;
       const double gain=block_gain(a,u,b,v,a,b,u,v);
       if(gain<0.)continue;
       candidates[count++]={-gain,I(du==1)+I(dv==1),I(du<=2)+I(dv<=2),
                            support(first)+support(second),first,second,u,v};
      }
     }
     std::sort(candidates.begin(),candidates.begin()+count,[](const Candidate& a,const Candidate& b){
      return std::tie(a.block_loss,a.leaves,a.low_degree,a.support,a.first,a.second)<
             std::tie(b.block_loss,b.leaves,b.low_degree,b.support,b.first,b.second);
     });
     const I new_support=count?common(a,b):-1;
     for(size_t ci=0;ci<count;++ci){
      const Candidate& c=candidates[ci];
      ++stats.attempted;
      bool valid;
      const I change=delta(c.first,c.second,a,c.u,b,c.v,a,b,c.u,c.v,valid,new_support);
      if(!valid || !policy.allow(current,current+change,1,stats))continue;
      const I old=current;
      commit(c.first,c.second,a,c.u,b,c.v,a,b,c.u,c.v,change,trace,false);
      current+=change;
      stats.gain+=change;
      ++stats.accepted;
      ++ohb_passes[pass];
      policy.committed(old,current,stats);
      const V low_degree=std::min(deg[c.u],deg[c.v]), high_degree=std::max(deg[c.u],deg[c.v]);
      const int kind=low_degree==1&&high_degree==2?1:low_degree==2&&high_degree==2?2:low_degree<=2?3:4;
      ++stats.kinds[kind];
      break;
     }
    }
    if(position && position%10000==0 && progress)
     progress(I(pass*pivots.size()+position),stats.accepted,current,stats.kinds);
   }
  }
  if(len!=deg)throw std::runtime_error("increase degree invariant");
  stats.current=current;
  stats.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
  return stats;
 }


 Stats decrease(I current,I low,I high,I sweep,Policy& policy,std::ofstream* trace){
  const auto started=std::chrono::steady_clock::now();
  Stats stats;
  ohb_passes.fill(0);
  ledger.clear();
  for(int pass=0;pass<2 && !policy.hit(current);++pass){
   if(pass==1 && ohb_passes[0]>0)break;
   const bool protect=pass==0;
   ++ohb_passes[2+pass];
   triangles();
   const auto maximum=supports.empty() ? 0 : *std::max_element(supports.begin(),supports.end());
   std::vector<size_t> starts(size_t(maximum)+1,0), order(m);
   for(I support_value:supports)++starts[size_t(support_value)];
   size_t total=0;
   for(size_t& start:starts){const size_t count=start;start=total;total+=count;}
   for(size_t i=0;i<m;++i)order[starts[size_t(supports[i])]++]=i;
   std::vector<std::vector<size_t>> intra_by_group(ohb_k);
   if(protect && ohb_k)for(size_t edge:order){
    const V a=V(edges[2*edge]),b=V(edges[2*edge+1]);
    if(same_group(a,b))intra_by_group[ohb_group[a]].push_back(edge);
   }
   std::vector<size_t> first_order(order.rbegin(),order.rend());
   if(ohb_k)std::stable_partition(first_order.begin(),first_order.end(),[&](size_t edge){
    return !same_group(V(edges[2*edge]),V(edges[2*edge+1]));
   });
   for(size_t pos=0;pos<m && !policy.hit(current);++pos){
    const size_t first=first_order[pos];
    if(!support(first))continue;
    const V a=V(edges[2*first]),b=V(edges[2*first+1]);
    const I group=protect && ohb_k && same_group(a,b) ? ohb_group[a] : -1;
    auto try_donor=[&](size_t second,bool intra){
     const V c=V(edges[2*second]),d=V(edges[2*second+1]);
     if(intra && (ohb_group[c]!=group || ohb_group[d]!=group))return false;
     if(a==c||a==d||b==c||b==d)return false;
     std::array<std::array<V,4>,2> rewires={{{a,c,b,d},{a,d,b,c}}};
     const double gain1=block_gain(a,b,c,d,a,c,b,d),gain2=block_gain(a,b,c,d,a,d,b,c);
     if(gain2>gain1)std::swap(rewires[0],rewires[1]);
     for(const auto& rewired:rewires){
      const auto [x,y,z,w]=rewired;
      if(block_gain(a,b,c,d,x,y,z,w)<0.)continue;
      ++stats.attempted;
      bool valid;
      const I change=delta(first,second,a,b,c,d,x,y,z,w,valid);
      if(!valid || !policy.allow(current,current+change,-1,stats))continue;
      const I old=current;
      commit(first,second,a,b,c,d,x,y,z,w,change,trace,true);
      current+=change;
      stats.gain+=change;
      ++stats.accepted;
      ++ohb_passes[pass];
      policy.committed(old,current,stats);
      return true;
     }
     return false;
    };
    bool success=false;
    if(group>=0){
     const auto& donors=intra_by_group[group];
     for(size_t i=0;i<std::min(size_t(12),donors.size()) && !success;++i)
      success=try_donor(donors[(pos*12+i+U(sweep))%donors.size()],true);
    }
    for(size_t i=0;i<std::min(size_t(8),m) && !success;++i)
     success=try_donor(order[(pos*8+i+U(sweep))%m],false);
   }
  }
  if(len!=deg)throw std::runtime_error("decrease degree invariant");
  stats.current=current;
  stats.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
  return stats;
 }
};
API const char* eq_error(){return error.c_str();}
API void* eq_create(I* edges,I n,I m,int threads){try{if(n<0||n>=0x80000000LL||m<0||threads<1)throw std::runtime_error("invalid dimensions");return new Graph(edges,(V)n,(size_t)m,threads);}catch(const std::exception& e){error=e.what();return nullptr;}}
API void eq_free(void* p){delete static_cast<Graph*>(p);}
API void eq_ohb_passes(void* p,I* output) {
 const auto& passes=static_cast<Graph*>(p)->ohb_passes;
 std::copy(passes.begin(),passes.end(),output);
}
API int eq_ohb_set(void* p,const I* labels,int k,const double* q){
 try{static_cast<Graph*>(p)->set_blocks(labels,k,q);return 0;}
 catch(const std::exception&e){error=e.what();return -1;}
}
API int eq_bind(void* p,I* edges,I m){try{static_cast<Graph*>(p)->bind(edges,(size_t)m);return 0;}catch(const std::exception& e){error=e.what();return -1;}}
API I eq_triangles(void* p){try{return static_cast<Graph*>(p)->triangles();}catch(const std::exception& e){error=e.what();return -1;}}
API I eq_common(void* p,I a,I b){try{return static_cast<Graph*>(p)->common((V)a,(V)b);}catch(const std::exception& e){error=e.what();return -1;}}
API int eq_sweep(void* p,int direction,I current,I low,I high,I sweep,int risk,I bl,I bh,I target,const char* a,const char* b,const char* den,Stats* result,Progress progress,const char* tracepath){
 try{Graph& g=*static_cast<Graph*>(p);Policy policy(risk,low,high,bl,bh,target,a,b,den,current);std::ofstream trace;if(tracepath&&*tracepath){trace.open(tracepath,std::ios::binary|std::ios::app);if(!trace)throw std::runtime_error("trace open");}*result=direction>0?g.increase(current,low,high,sweep,policy,progress,&trace):g.decrease(current,low,high,sweep,policy,&trace);return 0;}catch(const std::exception& e){error=e.what();return -1;}}
API I eq_ledger_count(void* p){return (I)static_cast<Graph*>(p)->ledger.size()/9;}
API const I* eq_ledger_data(void* p){return static_cast<Graph*>(p)->ledger.data();}
