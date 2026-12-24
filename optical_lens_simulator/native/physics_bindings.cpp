#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "physics_core.hpp"

namespace py = pybind11;
using namespace pybind11::literals;

namespace {
pc::Vec3 vec3(const py::array_t<double, py::array::c_style | py::array::forcecast>& a) {
    if (a.size() != 3) throw py::value_error("a vector must contain exactly 3 values");
    const auto v = a.unchecked<1>();
    return {v(0), v(1), v(2)};
}
py::array_t<double> array3(pc::Vec3 v) {
    py::array_t<double> out(3); auto a = out.mutable_unchecked<1>();
    a(0)=static_cast<double>(v.x); a(1)=static_cast<double>(v.y); a(2)=static_cast<double>(v.z); return out;
}
}

PYBIND11_MODULE(_physics_core, m) {
    m.doc() = "Unrestricted pybind11 bridge to the C++ optics calculation core";
    m.def("snell_angle_deg", [](long double n1, long double theta_deg, long double n2)->py::object {
        const long double s=(n1/n2)*std::sin(theta_deg*pc::pi/180);
        if(std::abs(s)>1) return py::none();
        return py::float_(static_cast<double>(std::asin(s)*180/pc::pi));
    });
    m.def("critical_angle_deg", [](long double n1,long double n2){
        if(n1<=n2) return 0.0; return static_cast<double>(pc::fresnel::critical_angle(n1,n2)*180/pc::pi);
    });
    m.def("fresnel", [](long double n1,long double n2,long double theta_deg,const std::string& polarization){
        const long double theta=theta_deg*pc::pi/180, sin_t=(n1/n2)*std::sin(theta); long double rs=1,rp=1;
        if(std::abs(sin_t)<=1){ const auto p=pc::fresnel::power(n1,n2,std::abs(std::cos(theta)),std::sqrt(1-sin_t*sin_t)); rs=p.rs; rp=p.rp; }
        const long double r=(polarization=="s_polarized"||polarization=="s")?rs:(polarization=="p_polarized"||polarization=="p")?rp:(rs+rp)/2;
        return py::dict("reflection"_a=static_cast<double>(r),"transmission"_a=static_cast<double>(1-r),"reflectance"_a=static_cast<double>(r),"transmittance"_a=static_cast<double>(1-r),"absorptance"_a=0.0);
    });
    m.def("lensmaker", [](long double nl,long double nm,long double r1,long double r2,long double d){
        const long double n=nl/nm, inv1=std::isinf(static_cast<double>(r1))?0:1/r1, inv2=std::isinf(static_cast<double>(r2))?0:1/r2;
        long double power=(n-1)*(inv1-inv2); if(d!=0&&inv1!=0&&inv2!=0) power+=(n-1)*(n-1)*d/(n*r1*r2);
        return pc::near_zero(power)?std::numeric_limits<double>::infinity():static_cast<double>(1/power);
    });
    m.def("intersect_sphere", [](const py::array_t<double>& origin,const py::array_t<double>& direction,const py::array_t<double>& center,long double radius)->py::object{
        const pc::Ray ray=pc::make_ray(vec3(origin),vec3(direction)); auto t=pc::geometry::intersect_sphere(ray,{vec3(center),radius});
        if(!t) return py::none(); return py::make_tuple(static_cast<double>(*t),array3(pc::point_at(ray,*t)));
    });
    m.def("surface_normal", [](const py::array_t<double>& point,const py::array_t<double>& center,bool concave){ auto n=pc::normalize(vec3(point)-vec3(center)); return array3(concave?-n:n); });
    m.def("refract", [](const py::array_t<double>& direction,const py::array_t<double>& normal,long double n1,long double n2)->py::object{
        auto result=pc::geometry::refract(vec3(direction),vec3(normal),n1,n2); if(result.total_internal_reflection) return py::none(); return array3(result.direction);
    });
    m.def("reflect", [](const py::array_t<double>& direction,const py::array_t<double>& normal){ return array3(pc::geometry::reflect(vec3(direction),vec3(normal))); });
}
